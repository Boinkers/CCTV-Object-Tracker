Detector models go here, as `.onnx` files. The replay site lists every file by its name, so
`YOLOX-L.onnx` shows as "YOLOX-L"; refresh the page after adding one. Git ignores the files.

LibreYOLO exports of YOLOv9, YOLOX and RT-DETR work, at any input size. RF-DETR and `.pt` files do
not work here yet. When you replace a model with a different one, give the file another name:
recordings are kept by name.
