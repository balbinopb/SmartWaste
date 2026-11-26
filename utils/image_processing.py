from io import BytesIO
from PIL import Image

def run_inference(model,image,confidence=0.25):
    """Run real Ultralytics inference and return PIL annotation plus parsed predictions."""
    result=model.predict(source=image,conf=confidence,imgsz=640,verbose=False)[0]
    plotted=result.plot()  # Ultralytics returns BGR pixels.
    annotated=Image.fromarray(plotted[:,:,::-1].copy())
    names=result.names
    detections=[]
    if result.boxes is not None:
        for box in result.boxes:
            class_id=int(box.cls.item())
            label=names.get(class_id,str(class_id)) if isinstance(names,dict) else names[class_id]
            xyxy=box.xyxy[0].tolist()
            detections.append({"class":label,"confidence":float(box.conf.item()),"bbox":[int(round(v)) for v in xyxy]})
    return annotated,detections

def image_to_png_bytes(image):
    buffer=BytesIO();image.save(buffer,format="PNG");return buffer.getvalue()
