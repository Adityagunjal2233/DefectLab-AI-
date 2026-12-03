# DefectLab AI — Complete College Project Starter

**Project title:** GAN-Based Synthetic Industrial Defect Generation System for Manufacturing Defect Simulation and Smart Quality Inspection.

This is a runnable web application plus starter ML training scripts. It is intentionally transparent about what is and is not trained.

## Current working features
- Local Flask website with responsive dashboard.
- Procedural illustrative defect sample generator (scratch, dent, crack, spot).
- Image upload and image-statistics analysis (brightness, contrast, edge energy).
- CSV inspection log export.
- Optional PyTorch DCGAN training script and labelled-image classifier training script.
- Folder structure for dataset and trained models.

## Important limitation
The website's current generator is **not a trained GAN**. The inspection page calculates image statistics and does **not** classify defects. The included training scripts are starting points; they need a suitable dataset, training time, evaluation, and integration before making AI-performance claims. Do not use this prototype to approve real manufactured parts.

## 1. Install Python on Windows
1. Download Python 3.12 from https://www.python.org/downloads/windows/
2. Run the installer and tick **Add python.exe to PATH**.
3. Open Command Prompt and verify:
   ```
   python --version
   python -m pip --version
   ```

## 2. Run the web simulation (no PyTorch required)
Extract the ZIP. Open the `DefectLabAI_Complete` folder in VS Code, then open Terminal:
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 in your browser. To stop the server, press Ctrl+C in the terminal.

If PowerShell blocks activation, use Command Prompt, or run:
```
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

## 3. Prepare training data
### GAN images
Place cropped industrial surface images in:
`data/gan_images/defect/`
The `defect` subfolder is required because the starter uses `torchvision.datasets.ImageFolder`.

Use images you have permission to use. Keep a record of source, class, and preprocessing. Do not mix validation/test images into training.

### Inspection classifier
Create one folder per label:
```
data/inspection/
  good/
  scratch/
  dent/
  crack/
  spot/
```
Put labelled JPG/PNG images into the correct folders. A very small dataset will produce unreliable results. Prefer many varied images per class and split data by physical part or source when possible to avoid near-duplicate leakage.

The MVTec Anomaly Detection dataset is a well-known research dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad. Check its licence/terms before use; its original organization may need adapting to this starter's folder layout.

## 4. Install AI dependencies
PyTorch installation varies by operating system and GPU. Start with the official selector: https://pytorch.org/get-started/locally/
Then, in the project terminal:
```
python -m pip install -r requirements-ai.txt
```
If installation fails, use the exact command provided by the official PyTorch selector for your system.

## 5. Train the GAN starter
After preparing `data/gan_images/defect/`:
```
python train_gan.py --epochs 20 --batch-size 16
```
Generated epoch previews appear in `outputs/gan/`. Generator weights are saved to `models/dcgan_generator.pth`. Training from scratch may take a long time and early samples may look poor. This starter trains a simple unconditional DCGAN, not a production-grade defect model.

## 6. Train the inspection classifier starter
After preparing at least two labelled classes in `data/inspection/`:
```
python train_inspector.py
```
It saves `models/inspector.pth` and `models/inspector_labels.json` and prints a validation report and confusion matrix. This script is a teaching baseline; use a separate held-out test set for final metrics. The current web app does not automatically load this model yet.

## Suggested project report sections
1. Abstract and problem statement
2. Existing system and proposed system
3. Architecture: dataset → preprocessing → GAN → synthetic samples → inspection model → report
4. Dataset source and licence/ethics
5. Methodology and training configuration
6. Results: sample grid, loss curves, precision/recall/F1, confusion matrix
7. Limitations and future work
8. Conclusion and references

## Troubleshooting
- `python is not recognized`: reinstall Python and tick Add to PATH, then reopen terminal.
- `No module named flask`: activate `.venv` and run `python -m pip install -r requirements.txt`.
- Port 5000 is busy: close another local Flask app or change the port at the bottom of `app.py`.
- GAN training says no images: create `data/gan_images/defect/` and add valid images.
- Training is slow: reduce batch size and epochs, and use CPU for a small demo if necessary.
