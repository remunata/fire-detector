# Fire Detector Application using Webcam

This is a simple demo application to showcase detectron2 model at detectiong fire. This app uses webcam to capture video and predict each frame using detectron2 model before show it in application.

There's two menus, the first one for detection and the second one for model evaluation.

This app was built with pyqt6 python. Please feel free to use and/or contribute to this repo.

## How to Use
1. Create .env file with template from [,env.template](.env.template) file.
2. Fill each models in .env file with folder path of detectron2 model.
3. Run the app with ```python src/app.py```.
