"""Explicitly armed, one-frame local diagnostic capture; disabled by default."""
import base64
import json
from pathlib import Path
import re
import time
import numpy as np


def capture_once(root,request,result,masks,hands):
    root=Path(root);pending=root/'capture-next.json'
    if not pending.is_file():return None
    if time.time()-pending.stat().st_mtime>600:return None
    config=json.loads(pending.read_text(encoding='utf-8'))
    name=config.get('id','')
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',name):raise ValueError('Invalid diagnostic ID')
    if config.get('protocolId')!=result['protocolId']:return None
    if result['guidance']['reason'] not in config.get('reasons',[]):return None
    destination=root/name
    # Claim before writing images: a write failure must not become recording.
    pending.rename(root/(name+'-consumed.json'))
    destination.mkdir(exist_ok=False)
    (destination/'input.jpg').write_bytes(base64.b64decode(request.imageBase64,validate=True))
    np.savez_compressed(destination/'masks.npz',masks=masks,hands=hands)
    (destination/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return str(destination)
