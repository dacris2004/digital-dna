"""Optional local camera and object detection; only aggregate features leave process."""
import argparse
import json
import math
import sys
import time
import urllib.request

from llm_advisor import NoRedirect
from visual_memory import validate
from camera_config import camera_index
from world_model import OBJECTS

VOC = ('background','aeroplane','bicycle','bird','boat','bottle','bus','car','cat',
       'chair','cow','diningtable','dog','horse','motorbike','person','pottedplant',
       'sheep','sofa','train','tvmonitor')


def extract(frame,previous=None):
    import cv2
    import numpy as np
    if frame is None or frame.ndim!=3 or frame.shape[2]!=3:
        raise ValueError('Expected BGR image')
    small=cv2.resize(frame,(64,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    blue,green,red=cv2.split(small)
    gray=.299*red+.587*green+.114*blue
    dx=np.abs(np.diff(gray,axis=1))
    dy=np.abs(np.diff(gray,axis=0))
    motion=float(np.mean(np.abs(gray-previous))) if previous is not None and previous.shape==gray.shape else 0.
    f={'brightness':float(gray.mean()),'contrast':float(gray.std()),'motion':motion,
       'red':float(red.mean()),'green':float(green.mean()),'blue':float(blue.mean()),
       'edges':float((dx.sum()+dy.sum())/(dx.size+dy.size))}
    return validate({k:min(1.,max(0.,v)) for k,v in f.items()}),gray


def object_boxes(net,frame,threshold=.5):
    """MobileNet-SSD Caffe VOC-style output [1,1,N,7]; not arbitrary models."""
    import cv2
    blob=cv2.dnn.blobFromImage(frame,0.007843,(300,300),(127.5,127.5,127.5),swapRB=False)
    net.setInput(blob)
    result=net.forward()
    if result.ndim!=4 or result.shape[0:2]!=(1,1) or result.shape[3]!=7:
        raise ValueError('Model does not have expected VOC SSD output shape')
    h,w=frame.shape[:2]
    boxes=[]
    for row in result[0,0]:
        if not all(math.isfinite(float(x)) for x in row):
            continue
        category=int(row[1]); confidence=float(row[2])
        if category<1 or category>=len(VOC) or confidence<threshold or confidence>1:
            continue
        x1,y1,x2,y2=[max(0,min(limit-1,int(float(v)*limit))) for v,limit in zip(row[3:7],(w,h,w,h))]
        if x2>x1 and y2>y1:
            boxes.append((VOC[category],confidence,(x1,y1,x2,y2)))
    return boxes


def load_face_detector():
    """Bundled frontal-face cascade; no identity model or face embeddings."""
    import cv2
    from pathlib import Path
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'))
    if cascade.empty():
        raise ValueError('Bundled frontal-face cascade unavailable; check OpenCV installation')
    return cascade


def face_boxes(cascade, frame):
    """Generic frontal-face localization for the local preview only."""
    import cv2
    h, w = frame.shape[:2]
    scale = min(1., 640 / w)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(frame, (sw, sh)) if (sw, sh) != (w, h) else frame
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    if sw < 30 or sh < 30:
        return []
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    boxes = []
    for x, y, bw, bh in rects:
        x1 = max(0, min(w - 1, int(x * w / sw)))
        y1 = max(0, min(h - 1, int(y * h / sh)))
        x2 = max(0, min(w - 1, int((x + bw) * w / sw)))
        y2 = max(0, min(h - 1, int((y + bh) * h / sh)))
        if x2 > x1 and y2 > y1:
            boxes.append(('face', None, (x1, y1, x2, y2)))
    return boxes


class LocalAPI:
    def __init__(self,port=8765):
        if type(port) is not int or not 1<=port<=65535:
            raise ValueError('Invalid loopback port')
        self.url=f'http://127.0.0.1:{port}'
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        self.token=self.request('/api/session')['token']

    def request(self,path,body=None):
        headers={}
        data=None
        if body is not None:
            data=json.dumps(body,allow_nan=False).encode()
            headers={'Content-Type':'application/json','X-DNA-Token':self.token}
        req=urllib.request.Request(self.url+path,data=data,headers=headers)
        with self.opener.open(req,timeout=3) as response:
            raw=response.read(65537)
        if len(raw)>65536:
            raise ValueError('API response too large')
        return json.loads(raw)

    def send(self,features):
        return self.request('/api/vision',validate(features))


def read_frame(capture, timeout=8., pump=None):
    """Retry transient empty frames during camera initialization or interruption."""
    deadline = time.monotonic() + timeout
    while True:
        ok, frame = capture.read()
        if ok and frame is not None and getattr(frame, 'size', 0) > 0:
            return frame
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('Camera opened but no valid frames received; stop other camera apps, check macOS camera permission, or try --camera 1 / --backend any')
        if pump is not None and pump() in (ord('q'), ord('Q'), 27):
            raise KeyboardInterrupt
        time.sleep(min(.1, remaining))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--camera',type=int,default=None,help='Overrides DIGITAL_DNA_CAMERA in environment or .env')
    parser.add_argument('--social',action='store_true',help='Opt in to anonymous face-presence observations in local dashboard')
    parser.add_argument('--backend',choices=('auto','avfoundation','any'),default='auto')
    parser.add_argument('--frame-timeout',type=float,default=8.,help='Retry window in seconds for missing frames')
    parser.add_argument('--probe',action='store_true',help='Test camera without API, preview or detection')
    parser.add_argument('--detect-person',action='store_true',help='Generic full-body and frontal-face detection, no identity recognition')
    parser.add_argument('--detect-face',action='store_true',help='Frontal-face detection only; local preview')
    parser.add_argument('--semantic',action='store_true',help='Opt in to non-person object category observations; requires local SSD model')
    parser.add_argument('--model-config',help='Local MobileNet-SSD VOC Caffe prototxt')
    parser.add_argument('--model-weights',help='Matching local caffemodel file')
    args=parser.parse_args()
    try:
        if args.camera is None:
            args.camera=camera_index()
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.frame_timeout) or not 1<=args.frame_timeout<=60:
        parser.error('Frame timeout must be 1..60 seconds')
    if args.camera<0 or bool(args.model_config)!=bool(args.model_weights):
        parser.error('Nonnegative camera index; both trusted model files or neither')
    if args.semantic and not args.probe and not args.model_config:
        parser.error('--semantic requires --model-config and --model-weights')
    try:
        import cv2
    except ImportError:
        parser.error('Install requirements-vision.txt first')
    capture=None
    api=None
    social_started=False
    semantic_started=False
    try:
        api=None if args.probe else LocalAPI(args.port)
        net=cv2.dnn.readNetFromCaffe(args.model_config,args.model_weights) if args.model_config and not args.probe else None
        faces=load_face_detector() if (args.detect_face or args.detect_person or args.social) and not args.probe else None
        hog=None
        if args.detect_person and not args.probe:
            hog=cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        backend=cv2.CAP_AVFOUNDATION if args.backend=='avfoundation' or (args.backend=='auto' and sys.platform=='darwin') else cv2.CAP_ANY
        capture=cv2.VideoCapture(args.camera,backend)
        if not capture.isOpened():
            raise ValueError('Camera unavailable; check OS permission and camera index')
        print(f'Camera {args.camera} opened ({capture.getBackendName()}); waiting for first valid frame...',flush=True)
        frame=read_frame(capture,args.frame_timeout)
        print(f'Valid frame: {frame.shape[1]}x{frame.shape[0]}',flush=True)
        if args.probe:
            return
        previous=None; next_sample=0.; boxes=[]; label='Starting'
        print('Camera active locally. Press Q in preview or Ctrl-C to stop.')
        while True:
            now=time.monotonic()
            if now>=next_sample:
                features,previous=extract(frame,previous)
                boxes=object_boxes(net,frame) if net is not None else []
                if args.semantic:
                    semantic_started=True
                    labels=sorted({name for name,_,_ in boxes if name in OBJECTS})
                    result=api.request('/api/scene',{'features':features,'labels':labels})
                else:
                    result=api.send(features)
                label=f"Cue {result['cue']} | samples {result['samples']} | motion {features['motion']:.3f}"
                if args.semantic:
                    label+=' | objects '+str(len(labels))
                if hog is not None:
                    # Bound detector input to 640 pixels wide.
                    h,w=frame.shape[:2]
                    scale=min(1.,640/w)
                    small=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
                    if small.shape[0]>=128 and small.shape[1]>=64:
                        rects,weights=hog.detectMultiScale(small,winStride=(8,8),padding=(8,8),scale=1.05)
                        for (x,y,bw,bh),weight in zip(rects,weights):
                            boxes.append(('person (HOG)',float(weight),(int(x/scale),int(y/scale),int((x+bw)/scale),int((y+bh)/scale))))
                if faces is not None:
                    detected_faces=face_boxes(faces,frame)
                    boxes.extend(detected_faces)
                    label+=f' | Faces: {len(detected_faces)}'
                    if args.social:
                        social_started=True
                        presence=api.request('/api/presence',{'detected':bool(detected_faces)})
                        label+=' | '+presence['status']
                next_sample=time.monotonic()+.5
            for name,confidence,(x1,y1,x2,y2) in boxes:
                color=(255,200,0) if name=='face' else (0,255,0)
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                caption=name if confidence is None else f'{name} {confidence:.2f}'
                cv2.putText(frame,caption,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            cv2.putText(frame,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),1)
            cv2.imshow('Digital DNA - local camera (Q to stop)',frame)
            if cv2.waitKey(1)&0xff in (ord('q'),ord('Q'),27):
                break
            if cv2.getWindowProperty('Digital DNA - local camera (Q to stop)',cv2.WND_PROP_VISIBLE)<1:
                break
            frame=read_frame(capture,args.frame_timeout,lambda:cv2.waitKey(1)&0xff)
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,KeyError,cv2.error) as exc:
        parser.exit(1,f'Camera stopped: {exc}\n')
    finally:
        if capture is not None:
            capture.release()
            cv2.destroyAllWindows()
        if semantic_started and api is not None:
            try:
                api.request('/api/objects',{'stop':True})
            except (OSError,ValueError,KeyError):
                pass
        if social_started and api is not None:
            try:
                api.request('/api/presence',{'stop':True})
            except (OSError,ValueError,KeyError):
                pass  # Server marks stale observations unknown.


if __name__=='__main__':
    main()
