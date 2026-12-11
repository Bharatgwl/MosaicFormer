# Minimal local demo commands

Open PowerShell and run these commands from the MosaicFormer folder.

```powershell
cd C:\Users\bhara\Desktop\LLM\MosaicFormer
```

Check that PyTorch can see the GPU:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Recommended short demonstration for the viva:

```powershell
python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 1 --max_train_batches 20 --eval_iter 5 --final_eval_iter 10 --models matched,full --amp --token_cache DATA/wikitext103_tokens.npy
```

This compares the parameter-matched GPT baseline with the full MosaicFormer. It saves a timestamped CSV in `RESULT`.

If the GPU is unavailable, remove `--amp`:

```powershell
python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 1 --max_train_batches 10 --eval_iter 3 --final_eval_iter 5 --models matched,full
```

Run the unit checks before the demonstration:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

For the viva, show these files:

1. `model.py` for the architecture.
2. `run_experiments.py` for the experiment runner.
3. `RESULT` for the saved CSV and architecture image.
4. `MosaicFormer_Minor_Project_Presentation_Updated.pptx` for the presentation.

Do not run a large training job during the viva. Use the short command above and explain that long runs use `--save_checkpoint` and `--checkpoint_dir CHECKPOINT`.
