#!/usr/bin/env python3
"""
Batch OCR / text extraction using Qwen2.5-VL-7B-Instruct (4‑bit).
Processes all PDF, JPG, PNG files from an input directory and writes one
JSON file per input file to an output directory.

Usage:
    python process.py --input_dir /input --output_dir /output [--ground_truth_dir /ground_truth]
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from pdf2image import convert_from_path
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

# ---------- Environment ----------
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ---------- Prompt ----------
DEFAULT_PROMPT = """Extract all visible text from this document page.
Return ONLY a JSON object with a single key "text": the complete extracted text."""

# ---------- Model loading (once) ----------
def load_model():
    """Load the quantized model and processor."""
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    print("🔄 Loading Qwen2.5-VL 7B (4‑bit). This may take 2‑3 minutes...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=quantization_config
    )
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        trust_remote_code=True
    )
    print("✅ Model loaded")
    return model, processor

# ---------- Single image extraction ----------
def extract_text_from_image(image, model, processor, prompt):
    """Extract text from a PIL Image and return JSON dict."""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }]
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    # Resize to save memory
    image = image.resize((800, int(image.height * 800 / image.width)), Image.Resampling.LANCZOS)
    inputs = processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            num_beams=1,
            pad_token_id=processor.tokenizer.pad_token_id
        )
    response = processor.decode(
        output_ids[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    # Try to extract JSON
    try:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            return {"text": response}
    except:
        return {"text": response}

# ---------- Process one file ----------
def process_file(file_path, model, processor, prompt, ground_truth_dir=None):
    """Process a single file (PDF or image) and return result dict."""
    ext = file_path.suffix.lower()
    results = []
    file_path = Path(file_path)

    if ext == '.pdf':
        print(f"   📄 Converting PDF: {file_path.name} (150 DPI)")
        images = convert_from_path(file_path, dpi=150)
        print(f"   🔍 {len(images)} page(s)")
        for idx, img in enumerate(images, start=1):
            print(f"      Page {idx}/{len(images)}")
            extracted = extract_text_from_image(img, model, processor, prompt)
            results.append({"page": idx, "extracted_json": extracted})
    elif ext in ['.jpg', '.jpeg', '.png']:
        print(f"   🖼️ Processing image: {file_path.name}")
        img = Image.open(file_path)
        extracted = extract_text_from_image(img, model, processor, prompt)
        results.append({"file": str(file_path), "extracted_json": extracted})
    else:
        print(f"   ⚠️ Skipping unsupported file: {file_path.name}")
        return None

    # Optionally load ground truth
    ground_truth_text = None
    if ground_truth_dir:
        gt_path = Path(ground_truth_dir) / file_path.with_suffix('.txt').name
        if gt_path.exists():
            with open(gt_path, 'r', encoding='utf-8') as f:
                ground_truth_text = f.read()

    return {
        "input_file": str(file_path),
        "ground_truth": ground_truth_text,
        "results": results
    }

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Batch OCR with Qwen2.5-VL")
    parser.add_argument("--input_dir", required=True, help="Root directory with PDF/images")
    parser.add_argument("--output_dir", required=True, help="Root directory for JSON outputs")
    parser.add_argument("--ground_truth_dir", help="Optional ground truth root")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Extraction prompt")
    args = parser.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    gt_root = Path(args.ground_truth_dir) if args.ground_truth_dir else None

    if not input_root.is_dir():
        print(f"❌ Input directory not found: {input_root}")
        sys.exit(1)

    output_root.mkdir(parents=True, exist_ok=True)
    if gt_root:
        gt_root.mkdir(parents=True, exist_ok=True)

    # Find all supported files
    extensions = ['.pdf', '.jpg', '.jpeg', '.png']
    files = []
    for ext in extensions:
        files.extend(input_root.rglob(f'*{ext}'))
    print(f"📁 Found {len(files)} file(s) to process")

    if not files:
        print("⚠️ No supported files found. Exiting.")
        return

    # Load model once
    model, processor = load_model()

    # Process each file
    for file_path in files:
        rel_path = file_path.relative_to(input_root)
        out_path = output_root / rel_path.with_suffix('.json')
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n▶️ Processing: {rel_path}")
        result = process_file(file_path, model, processor, args.prompt, gt_root)

        if result is None:
            continue

        # Write JSON
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved: {out_path}")

    print("\n🎉 All done!")

if __name__ == "__main__":
    main()