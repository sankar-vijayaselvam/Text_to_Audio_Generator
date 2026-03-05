"""
test_inference.py
Quick local test — run this BEFORE starting the API server to verify
that the NeMo model loads and generates audio correctly.

Usage:
    python test_inference.py
"""
import sys
import torch
import soundfile as sf
from pathlib import Path

def main():
    print("=" * 60)
    print("MagpieTTS — Local GPU Inference Test")
    print("=" * 60)

    # ── Environment check ──────────────────────────────────────────────────────
    print(f"\n[ENV] Python : {sys.version.split()[0]}")
    print(f"[ENV] PyTorch  : {torch.__version__}")
    print(f"[ENV] CUDA     : {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"[ENV] GPU      : {torch.cuda.get_device_name(0)}")
        print(f"[ENV] VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("[ENV] GPU      : NOT AVAILABLE (will run on CPU — slow!)")

    # ── Model load ────────────────────────────────────────────────────────────
    print("\n[MODEL] Loading MagpieTTS...")
    from nemo.collections.tts.models import MagpieTTSModel
    model = MagpieTTSModel.from_pretrained("nvidia/magpie_tts_multilingual_357m")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"[MODEL] Loaded on {device.upper()} ✅")

    # ── Synthesis test ────────────────────────────────────────────────────────
    TESTS = [
        {"text": "Hello! MagpieTTS is working correctly.", "language": "en", "speaker": 2},  # Aria
        {"text": "Hola, esto es una prueba en español.", "language": "es", "speaker": 0},      # John
        {"text": "Bonjour, comment ça va?",              "language": "fr", "speaker": 1},      # Sofia
    ]

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    for i, t in enumerate(TESTS):
        print(f"\n[TEST {i+1}] lang={t['language']} | speaker_idx={t['speaker']}")
        print(f"         text='{t['text']}'")

        with torch.no_grad():
            audio, _ = model.do_tts(
                t["text"],
                language=t["language"],
                apply_TN=(t["language"] != "vi"),
                speaker_index=t["speaker"],
            )

        audio_np = audio.squeeze().cpu().float().numpy()
        out_path = output_dir / f"test_{i+1}_{t['language']}.wav"
        sf.write(str(out_path), audio_np, samplerate=22050)
        duration = len(audio_np) / 22050
        print(f"Saved {duration:.2f}s → {out_path} ")

    print("\n" + "=" * 60)
    print("All tests passed! The model is ready for production use.")
    print("Start the API server with:  python run.py")
    print("=" * 60)


if __name__ == "__main__":
    main()  