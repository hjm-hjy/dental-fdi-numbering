import requests, struct, zlib, os, json, sys
URL="https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/training_data.zip"
HERE=os.path.dirname(os.path.abspath(__file__))
entries={e['name']:e for e in json.load(open(os.path.join(HERE,'zip_index.json')))}
_s=requests.Session()
def fetch_range(start,end):
    for attempt in range(4):
        try:
            r=_s.get(URL, headers={"Range":f"bytes={start}-{end}"}, timeout=120)
            r.raise_for_status()
            if r.status_code!=206: raise RuntimeError(r.status_code)
            return r.content
        except Exception as e:
            if attempt==3: raise
            print("retry",start,e,flush=True)
def extract(name, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path)>0:
        return out_path
    e=entries[name]
    hdr=fetch_range(e['offset'], e['offset']+29)
    assert hdr[:4]==b'PK\x03\x04'
    fnlen, extralen=struct.unpack_from('<HH', hdr, 26)
    data_start=e['offset']+30+fnlen+extralen
    comp=fetch_range(data_start, data_start+e['comp']-1)
    if e['method']==8:
        data=zlib.decompress(comp, -15)
    elif e['method']==0:
        data=comp
    else:
        raise RuntimeError(e['method'])
    assert len(data)==e['uncomp'], (len(data), e['uncomp'])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path,'wb') as f: f.write(data)
    return out_path
if __name__=='__main__':
    name='training_data/quadrant_enumeration/train_quadrant_enumeration.json'
    out=os.path.join(HERE,'train_quadrant_enumeration.json')
    extract(name,out); print(out, os.path.getsize(out))
