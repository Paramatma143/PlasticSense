# PlasticSense original-dashboard browser demo

Adapted from the supplied original PlasticSense dashboard and portal HTML/CSS. The main dashboard, charts, intake modal, result card, QR panel, and customer wallet preserve the original visual structure. The deployed demo is static and independent of the working Python and firmware project.

## Install
Extract this ZIP into the repository on branch `cloud-demo`. Overwrite the old demo's files when prompted; the ZIP does not include or modify your ONNX model, Python code, firmware or database.

Keep the already-exported model at `web-demo/models/plasticsense.onnx`.
Expected model: float32 RGB input [1,3,640,640], output [1,10,8400] with bounding boxes followed by PET, HDPE, PVC, LDPE, PP, PS scores. The model uses 640 px letterboxing, confidence threshold 0.35 and NMS IoU of 0.45. Check class order against your export if it differs.

## Local testing
```bash
python -m http.server 8082 --bind 127.0.0.1 --directory web-demo
```
Open http://localhost:8082. Click INPUT PLASTIC WASTE, grant camera permission, then select a camera (laptop or USB) after permissions allow it to be listed. If the camera is unavailable, close other camera applications, check browser/OS permissions, use Start camera / retry, or upload an image.

The first inference downloads ONNX Runtime Web and the 37 MB model. It may take a while, and internet access to jsDelivr is required unless the runtime is cached. Model inference repeats serially while the camera is active; the annotated display updates at the speed of CPU/WASM inference rather than guaranteed camera FPS. The camera stops on leaving intake, processing, or page exit. Actual image/model inference must be tested using your model in a real browser.

## Reward flow
1. Open the customer portal using the QR card **Open Customer Portal** link in another tab of the SAME browser and origin.
2. Link the one-time demo session. There is no password, account server or UPI.
3. On the dashboard, scan one supported plastic candidate. Enter a simulated weight (1–5000 g), then confirm.
4. The dashboard shows the original result panel and adds a local history record. Linked sessions credit prototype customer points. Unlinked deposits do not credit the customer wallet.
5. The customer portal shows the wallet and history. 100 demo points may be exchanged for a demo voucher worth ₹10; no financial transactions occur.

The machine QR URL opens on other devices once hosted, but its claim and wallet data are not shared with other browsers or phones. A backend with authenticated sessions and a shared database is required for that. Browser data can be cleared with Clear All. Synthetic Demo Data helps display charts but does not award points. Browser-local storage is not a secure or authoritative ledger.

The model predicts visually from RGB images; it does not chemically verify polymer composition. The mechanical/chemical assignment is the prototype's rule and is not a universal recyclability guarantee.

## Deploy
The GitHub Actions workflow deploys the `web-demo/` folder from the `cloud-demo` branch. Enable GitHub Actions as the Pages source. If the `github-pages` deployment environment is restricted to the default branch, explicitly allow the cloud-demo branch. Only deploy publicly if you have rights to distribute the model and included assets. Public static sites allow anyone to download the ONNX file.

## Unit tests
```bash
node --test web-demo/detector.test.mjs web-demo/demo-store.test.mjs
```
Tests cover tensor shape/decoding, class-aware NMS, coordinate mapping, incentive rates, QR claim, deposit credit, history reset and redemption duplicate prevention. No physical hardware or original project database is used.
