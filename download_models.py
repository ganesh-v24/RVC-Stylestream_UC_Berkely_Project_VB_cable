"""
download_models.py - Downloads StyleStream checkpoints and target style examples
Run: python download_models.py
"""
import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).parent

def main():
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub not installed.")
        print("Run: pip install huggingface_hub")
        sys.exit(1)

    ckpt_dir = REPO_ROOT / "assets" / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Downloading StyleStream checkpoints from HuggingFace...")
    print("=" * 60)

    checkpoints = [
        "stylizer-no-style-enc.ckpt",
        "destylizer.ckpt",
        "vocos_causal_best.ckpt",
    ]

    for ckpt in checkpoints:
        dest = ckpt_dir / ckpt
        if dest.exists():
            print(f"  [SKIP] {ckpt} (already exists)")
            continue
        print(f"  Downloading {ckpt}...")
        try:
            hf_hub_download(
                repo_id="Louis0324/StyleStream",
                filename=ckpt,
                repo_type="model",
                local_dir=str(ckpt_dir),
            )
            print(f"  [OK] {ckpt}")
        except Exception as e:
            print(f"  [ERROR] {ckpt}: {e}")

    print()
    print("=" * 60)
    print("Downloading target style packages...")
    print("=" * 60)

    target_dir = REPO_ROOT / "assets" / "target_examples"
    target_dir.mkdir(parents=True, exist_ok=True)

    styles = ["british", "hindi", "arabic", "sad", "fear", "happy", "whisper"]
    for style in styles:
        style_dir = target_dir / style
        wav_ok  = (style_dir / f"{style}.wav").exists() or any(style_dir.glob("*.wav")) if style_dir.exists() else False
        npy_ok  = (style_dir / f"{style}.npy").exists() or any(style_dir.glob("*.npy")) if style_dir.exists() else False
        if wav_ok and npy_ok:
            print(f"  [SKIP] {style} (already exists)")
            continue
        print(f"  Downloading {style} style...")
        style_dir.mkdir(parents=True, exist_ok=True)
        for ext in [".wav", ".npy"]:
            fname = f"assets/target_examples/{style}/{style}{ext}"
            try:
                hf_hub_download(
                    repo_id="Louis0324/StyleStream",
                    filename=fname,
                    repo_type="model",
                    local_dir=str(REPO_ROOT),
                )
                print(f"    [OK] {style}{ext}")
            except Exception as e:
                print(f"    [WARN] {style}{ext}: {e}")

    print()
    print("=" * 60)
    print("Download complete!")
    print(f"  Checkpoints : {ckpt_dir}")
    print(f"  Styles      : {target_dir}")
    print()
    print("Now run:  python stylestream_app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
