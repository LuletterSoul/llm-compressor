import base64
from io import BytesIO

import torch
from compressed_tensors.offload import dispatch_model
from datasets import load_dataset
from tqdm.auto import tqdm

# Note: `qwen_vl_utils` is an optional utility for processing vision inputs for Qwen.
# It may pull in `av` (PyAV) which requires system ffmpeg/libav dev libs.
# If it's not available, we provide a minimal fallback for image-only usage.
try:
    from qwen_vl_utils import process_vision_info  # type: ignore
except ModuleNotFoundError:
    def process_vision_info(messages):  # type: ignore
        # Minimal fallback: extract PIL images from messages; no video support.
        image_inputs = []
        for msg in messages:
            for part in msg.get("content", []):
                if part.get("type") == "image" and "image" in part:
                    image_inputs.append(part["image"])
        return image_inputs, None

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier

# Load model.
model_id = "Qwen/Qwen3-VL-2B-Instruct"
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype="auto")
processor = AutoProcessor.from_pretrained(model_id)

# Oneshot arguments
DATASET_ID = "lmms-lab/flickr30k"
DATASET_SPLIT = "test[:512]"
NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# Load dataset and preprocess.
ds = load_dataset(DATASET_ID, split=DATASET_SPLIT)
ds = ds.shuffle(seed=42)


# Apply chat template and tokenize inputs.
def preprocess_and_tokenize(example):
    # preprocess
    buffered = BytesIO()
    example["image"].save(buffered, format="PNG")
    encoded_image = base64.b64encode(buffered.getvalue())
    encoded_image_text = encoded_image.decode("utf-8")
    base64_qwen = f"data:image;base64,{encoded_image_text}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": base64_qwen},
                {"type": "text", "text": "What does the image show?"},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    # tokenize
    return processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
    )


ds = ds.map(preprocess_and_tokenize, remove_columns=ds.column_names)


# Define a oneshot data collator for multimodal inputs.
def data_collator(batch):
    assert len(batch) == 1
    return {key: torch.tensor(value) for key, value in batch[0].items()}


# Recipe
recipe = AWQModifier(
    scheme="W4A16",
    ignore=["re:.*lm_head", "re:.*visual.*"],
    duo_scaling=False,
)

# Perform oneshot
oneshot(
    model=model,
    tokenizer=model_id,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    data_collator=data_collator,
    sequential_targets=["Qwen3VLTextDecoderLayer"],
)

# Evaluate MMMU_val after oneshot quantization.
# MMMU requires short-form multiple choice accuracy.


def _mmmu_build_prompt(question, options):
    # options: dict like {"A": "...", "B": "..."}
    # Keep the answer format strict for parsing.
    opts_text = "\n".join([f"{k}. {v}" for k, v in options.items()])
    return (
        "You are an expert test-taker. Choose the best answer.\n"
        f"Question: {question}\n"
        f"Options:\n{opts_text}\n"
        "Answer with a single letter (A, B, C, D, E, or F) and nothing else."
    )


@torch.inference_mode()
def eval_mmmu_val(
    model,
    processor,
    max_samples=128,
    seed=42,
    max_new_tokens=4,
):
    # Dataset: https://huggingface.co/datasets/MMMU/MMMU
    # Split "validation" is commonly referred to as MMMU_val.
    ds_mmmu = load_dataset("MMMU/MMMU", "all", split="validation")
    ds_mmmu = ds_mmmu.shuffle(seed=seed)
    if max_samples is not None:
        ds_mmmu = ds_mmmu.select(range(min(max_samples, len(ds_mmmu))))

    # Ensure the quantized model is properly dispatched/offloaded for generation.
    dispatch_model(model)

    y_true = []
    y_pred = []

    for ex in tqdm(ds_mmmu, desc="MMMU_val eval", leave=False):
        # Some examples may have no image; processor expects images only when present.
        question = ex["question"]
        options = ex["options"]  # dict of choices
        answer = ex["answer"]  # ground truth letter

        prompt_text = _mmmu_build_prompt(question, options)

        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt_text}]}]
        if ex.get("image") is not None:
            buffered = BytesIO()
            ex["image"].save(buffered, format="PNG")
            encoded_image = base64.b64encode(
                buffered.getvalue()).decode("utf-8")
            base64_qwen = f"data:image;base64,{encoded_image}"
            messages[0]["content"].insert(
                0, {"type": "image", "image": base64_qwen})

        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=False,
            truncation=True,
            return_tensors="pt",
        ).to(model.device)

        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = processor.decode(out[0], skip_special_tokens=True).strip()

        # Parse first standalone A-F letter from the model output.
        pred = None
        for ch in decoded:
            if ch in ["A", "B", "C", "D", "E", "F"]:
                pred = ch
                break
        if pred is None:
            pred = "?"

        y_true.append(answer)
        y_pred.append(pred)

    # accuracy expects label ids; use string labels and compute ourselves to handle "?".
    correct = sum(int(p == t) for p, t in zip(y_pred, y_true))
    acc = correct / max(1, len(y_true))
    return {"accuracy": acc, "num_samples": len(y_true)}


print("========== MMMU_val ACCURACY (POST-ONESHOT) ==============")
mmmu_metrics = eval_mmmu_val(model=model, processor=processor, max_samples=128)
print(mmmu_metrics)
print("==========================================================")

# Confirm generations of the quantized model look sane.
print("========== SAMPLE GENERATION ==============")
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "http://images.cocodataset.org/train2017/000000231895.jpg",
            },
            {"type": "text", "text": "Please describe the animal in this image\n"},
        ],
    }
]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[prompt],
    images=image_inputs,
    videos=video_inputs,
    padding=False,
    max_length=MAX_SEQUENCE_LENGTH,
    truncation=True,
    return_tensors="pt",
).to(model.device)
output = model.generate(**inputs, max_new_tokens=100)
print(processor.decode(output[0], skip_special_tokens=True))
print("==========================================")


# Save to disk compressed.
SAVE_DIR = model_id.rstrip("/").split("/")[-1] + "-W4A16"
model.save_pretrained(SAVE_DIR, save_compressed=True)
processor.save_pretrained(SAVE_DIR)
