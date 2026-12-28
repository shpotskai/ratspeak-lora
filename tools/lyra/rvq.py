import numpy as np
from ai_edge_litert.interpreter import Interpreter
M='/home/claude/lyra/lyra/model_coeffs/'
q=Interpreter(M+'quantizer.tflite'); qe=q.get_signature_runner('encode'); qd=q.get_signature_runner('decode')
base=qd(encoding_indices=np.full((46,1,1),-1,np.int32))['output_0'].reshape(-1)
print('base max',abs(base).max())
cb=np.zeros((46,16,64),np.float32)
for i in range(46):
    for k in range(16):
        idx=np.full((46,1,1),-1,np.int32); idx[i,0,0]=k
        cb[i,k]=qd(encoding_indices=idx)['output_0'].reshape(-1)-base
np.save('codebooks.npy',cb)
# verify encode/decode on random-ish features from encoder
rng=np.random.default_rng(1)
exec(open('lyra_py.py').read().split('from pesq import pesq')[0].split("enc=Interpreter")[0])
import soundfile as sf
enc=Interpreter(M+'soundstream_encoder.tflite'); enc.allocate_tensors()
ei=enc.get_input_details()[0]; eo=enc.get_output_details()[0]
x,_=sf.read('/home/claude/lyra/lyra/testdata/sample1_16kHz.wav',dtype='float32')
mism=0; maxdec=0
for f in range(150):
    enc.set_tensor(ei['index'],x[f*320:(f+1)*320].reshape(1,320)); enc.invoke()
    feat=enc.get_tensor(eo['index']).reshape(-1)
    for nq in (16,30):
        ref=qe(input_frames=feat.reshape(1,1,64),num_quantizers=np.array(nq,np.int32))['output_0'].reshape(-1)[:nq]
        r=feat.copy(); mine=[]
        for i in range(nq):
            d=((cb[i]-r)**2).sum(1); k=int(d.argmin()); mine.append(k); r=r-cb[i][k]
        if list(ref)!=mine: mism+=1
        full=np.full((46,1,1),-1,np.int32); full[:nq,0,0]=ref
        dec=qd(encoding_indices=full)['output_0'].reshape(-1)
        mydec=base+cb[np.arange(nq),ref].sum(0)
        maxdec=max(maxdec,abs(dec-mydec).max())
print('encode mismatches',mism,'/300  max decode diff',maxdec)
