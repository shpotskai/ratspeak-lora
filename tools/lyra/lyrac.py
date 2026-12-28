"""Compile Lyra V2 TFLite graphs into a tiny op list + a numpy reference runner.

The same op list is serialized to a binary file that the Rust engine executes.
Int8 tensors are kept as float32 values snapped to their quantization grid.
"""
import struct, sys
import numpy as np
import tflite

OPN = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith('_')}
TT = {v: k for k, v in tflite.TensorType.__dict__.items() if not k.startswith('_')}

# op ids for the binary format
OPS = ['RESHAPE', 'READ_VARIABLE', 'ASSIGN_VARIABLE', 'CONCATENATION', 'STRIDED_SLICE',
       'CONV_2D', 'DEPTHWISE_CONV_2D', 'TRANSPOSE_CONV', 'LEAKY_RELU', 'ADD', 'SUB',
       'QUANTIZE', 'DEQUANTIZE', 'SPLIT']
ACT_NONE, ACT_RELU, ACT_RELU6, ACT_RELU_N1_TO_1 = 0, 1, 3, 2


def opts(op, cls):
    t = op.BuiltinOptions()
    o = cls()
    o.Init(t.Bytes, t.Pos)
    return o


class Graph:
    def __init__(self, path):
        buf = open(path, 'rb').read()
        self.m = m = tflite.Model.GetRootAsModel(buf, 0)
        self.sg = sg = m.Subgraphs(0)
        self.tensors = []
        for i in range(sg.TensorsLength()):
            T = sg.Tensors(i)
            shape = [int(v) for v in T.ShapeAsNumpy()] if T.ShapeLength() else []
            q = T.Quantization()
            scale = zp = None
            qdim = 0
            if q is not None and q.ScaleLength() > 0:
                scale = q.ScaleAsNumpy().astype(np.float32)
                zp = q.ZeroPointAsNumpy().astype(np.int64)
                qdim = q.QuantizedDimension()
            b = m.Buffers(T.Buffer())
            data = None
            if b.DataLength() > 0:
                raw = b.DataAsNumpy().tobytes()
                ty = TT[T.Type()]
                dt = {'FLOAT32': np.float32, 'INT32': np.int32, 'INT8': np.int8}[ty]
                data = np.frombuffer(raw, dt).reshape(shape) if shape else np.frombuffer(raw, dt)
            self.tensors.append(dict(name=T.Name().decode(), type=TT[T.Type()], shape=shape,
                                     scale=scale, zp=zp, qdim=qdim, data=data))
        # variables: resource tensor -> var id via VarHandle shared_name
        self.var_of = {}
        names = {}
        def handle_name(op):
            o = opts(op, tflite.VarHandleOptions)
            return (o.Container() or b'').decode() + '/' + (o.SharedName() or b'').decode()
        for s in range(m.SubgraphsLength()):
            g = m.Subgraphs(s)
            for oi in range(g.OperatorsLength()):
                op = g.Operators(oi)
                code = self.code(op)
                if code == 'VAR_HANDLE':
                    n = handle_name(op)
                    names.setdefault(n, len(names))
                    if s == 0:
                        self.var_of[int(op.OutputsAsNumpy()[0])] = names[n]
        self.nvars = len(names)
        # initial values from the init subgraph
        self.var_init = [None] * self.nvars
        g = m.Subgraphs(1)
        res = {}
        for oi in range(g.OperatorsLength()):
            op = g.Operators(oi)
            code = self.code(op)
            if code == 'VAR_HANDLE':
                res[int(op.OutputsAsNumpy()[0])] = names[handle_name(op)]
            elif code == 'ASSIGN_VARIABLE':
                r, v = [int(x) for x in op.InputsAsNumpy()]
                T = g.Tensors(v)
                b = m.Buffers(T.Buffer())
                arr = np.frombuffer(b.DataAsNumpy().tobytes(), np.float32).reshape([int(s) for s in T.ShapeAsNumpy()])
                self.var_init[res[r]] = arr.copy()
        assert all(v is not None for v in self.var_init)
        # op list
        self.ops = []
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            code = self.code(op)
            if code in ('CALL_ONCE', 'VAR_HANDLE'):
                continue
            ins = [int(t) for t in op.InputsAsNumpy()]
            outs = [int(t) for t in op.OutputsAsNumpy()]
            p = {}
            if code == 'CONV_2D':
                o = opts(op, tflite.Conv2DOptions)
                p = dict(pad=o.Padding(), sw=o.StrideW(), sh=o.StrideH(), act=o.FusedActivationFunction(),
                         dw=o.DilationWFactor(), dh=o.DilationHFactor())
            elif code == 'DEPTHWISE_CONV_2D':
                o = opts(op, tflite.DepthwiseConv2DOptions)
                p = dict(pad=o.Padding(), sw=o.StrideW(), sh=o.StrideH(), act=o.FusedActivationFunction(),
                         dw=o.DilationWFactor(), dh=o.DilationHFactor(), mult=o.DepthMultiplier())
            elif code == 'TRANSPOSE_CONV':
                o = opts(op, tflite.TransposeConvOptions)
                p = dict(pad=o.Padding(), sw=o.StrideW(), sh=o.StrideH(), act=o.FusedActivationFunction())
            elif code == 'LEAKY_RELU':
                p = dict(alpha=opts(op, tflite.LeakyReluOptions).Alpha())
            elif code == 'CONCATENATION':
                o = opts(op, tflite.ConcatenationOptions)
                p = dict(axis=o.Axis(), act=o.FusedActivationFunction())
            elif code in ('ADD', 'SUB'):
                cls = tflite.AddOptions if code == 'ADD' else tflite.SubOptions
                p = dict(act=opts(op, cls).FusedActivationFunction())
            elif code == 'STRIDED_SLICE':
                o = opts(op, tflite.StridedSliceOptions)
                p = dict(bm=o.BeginMask(), em=o.EndMask(), sm=o.ShrinkAxisMask(), el=o.EllipsisMask(), nm=o.NewAxisMask())
                assert p['el'] == 0 and p['nm'] == 0 and p['sm'] == 0, p
            elif code == 'SPLIT':
                p = dict(n=opts(op, tflite.SplitOptions).NumSplits())
            assert code in OPS, code
            self.ops.append((code, ins, outs, p))
        self.inp = int(sg.InputsAsNumpy()[0])
        self.out = int(sg.OutputsAsNumpy()[0])

    def code(self, op):
        oc = self.m.OperatorCodes(op.OpcodeIndex())
        return OPN[max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())]

    # real-valued constant (dequantized)
    def const(self, t):
        T = self.tensors[t]
        d = T['data']
        if T['type'] == 'FLOAT32':
            return d.astype(np.float32)
        if T['type'] in ('INT8', 'INT32') and T['scale'] is not None:
            sc = T['scale']; z = T['zp']
            if len(sc) > 1:
                shp = [1] * d.ndim; shp[T['qdim']] = -1
                sc = sc.reshape(shp); z = z.reshape(shp)
            return ((d.astype(np.int64) - z) * sc).astype(np.float32)
        return d


def snap(T, x):
    """Round a real tensor to the tensor's int8 grid (if quantized)."""
    if T['type'] != 'INT8' or T['scale'] is None:
        return x.astype(np.float32)
    s = float(T['scale'][0]); z = int(T['zp'][0])
    v = x / s
    q = np.clip(np.sign(v) * np.floor(np.abs(v) + 0.5) + z, -128, 127)
    return ((q - z) * s).astype(np.float32)


def act(x, a):
    if a == ACT_NONE:
        return x
    if a == ACT_RELU:
        return np.maximum(x, 0)
    if a == ACT_RELU6:
        return np.clip(x, 0, 6)
    if a == ACT_RELU_N1_TO_1:
        return np.clip(x, -1, 1)
    raise ValueError(a)


def pad_amount(n_in, k, s, d, pad, n_out):
    if pad == 1:  # VALID
        return 0
    eff = (k - 1) * d + 1
    total = max((n_out - 1) * s + eff - n_in, 0)
    return total // 2


class Runner:
    def __init__(self, g):
        self.g = g
        self.vars = [v.copy() for v in g.var_init]

    def run(self, x):
        g = self.g
        val = {}
        def get(t):
            if t in val:
                return val[t]
            T = g.tensors[t]
            if T['data'] is not None:
                return g.const(t)
            raise KeyError(t)
        val[g.inp] = x.astype(np.float32)
        for code, ins, outs, p in g.ops:
            To = g.tensors[outs[0]] if outs else None
            if code == 'RESHAPE':
                r = get(ins[0]).reshape(To['shape'])
            elif code == 'READ_VARIABLE':
                r = self.vars[g.var_of[ins[0]]].copy()
            elif code == 'ASSIGN_VARIABLE':
                self.vars[g.var_of[ins[0]]] = get(ins[1]).copy()
                continue
            elif code == 'CONCATENATION':
                r = act(np.concatenate([get(t) for t in ins], axis=p['axis']), p['act'])
            elif code == 'STRIDED_SLICE':
                x0 = get(ins[0]); b = g.const(ins[1]); e = g.const(ins[2]); st = g.const(ins[3])
                sl = []
                for ax in range(x0.ndim):
                    bb = None if p['bm'] >> ax & 1 else int(b[ax])
                    ee = None if p['em'] >> ax & 1 else int(e[ax])
                    sl.append(slice(bb, ee, int(st[ax])))
                r = x0[tuple(sl)]
            elif code in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
                x0 = get(ins[0]); w = g.const(ins[1])
                bias = g.const(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
                r = conv(x0, w, bias, p, code == 'DEPTHWISE_CONV_2D', To['shape'])
                r = act(r, p['act'])
            elif code == 'TRANSPOSE_CONV':
                oshape = [int(v) for v in g.const(ins[0])]
                w = g.const(ins[1]); x0 = get(ins[2])
                bias = g.const(ins[3]) if len(ins) > 3 and ins[3] >= 0 else None
                r = tconv(x0, w, bias, p, oshape)
                r = act(r, p['act'])
            elif code == 'LEAKY_RELU':
                x0 = get(ins[0]); r = np.where(x0 >= 0, x0, x0 * p['alpha'])
            elif code == 'ADD':
                r = act(get(ins[0]) + get(ins[1]), p['act'])
            elif code == 'SUB':
                r = act(get(ins[0]) - get(ins[1]), p['act'])
            elif code in ('QUANTIZE', 'DEQUANTIZE'):
                r = get(ins[0])
            elif code == 'SPLIT':
                axis = int(np.asarray(g.const(ins[0])).reshape(-1)[0])
                parts = np.split(get(ins[1]), p['n'], axis=axis)
                for t, part in zip(outs, parts):
                    val[t] = snap(g.tensors[t], part)
                continue
            val[outs[0]] = snap(To, r)
        return val[g.out]


def conv(x, w, bias, p, depthwise, oshape):
    # x: [1,H,W,C] ; w: conv [O,kh,kw,I] / depthwise [1,kh,kw,C*m]
    _, H, W, C = x.shape
    _, OH, OW, O = oshape
    kh, kw = w.shape[1], w.shape[2]
    ph = pad_amount(H, kh, p['sh'], p['dh'], p['pad'], OH)
    pw = pad_amount(W, kw, p['sw'], p['dw'], p['pad'], OW)
    out = np.zeros((1, OH, OW, O), np.float64)
    for i in range(kh):
        for j in range(kw):
            ys = np.arange(OH) * p['sh'] + i * p['dh'] - ph
            xs = np.arange(OW) * p['sw'] + j * p['dw'] - pw
            vy = (ys >= 0) & (ys < H); vx = (xs >= 0) & (xs < W)
            patch = np.zeros((OH, OW, C))
            patch[np.ix_(vy, vx)] = x[0][np.ix_(ys[vy], xs[vx])]
            if depthwise:
                m = p['mult']
                out[0] += np.repeat(patch, m, axis=-1) * w[0, i, j]
            else:
                I = w.shape[3]; G = C // I; og = O // G
                for gi in range(G):
                    out[0][..., gi*og:(gi+1)*og] += patch[..., gi*I:(gi+1)*I] @ w[gi*og:(gi+1)*og, i, j, :].T
    if bias is not None:
        out += bias
    return out.astype(np.float32)


def tconv(x, w, bias, p, oshape):
    # w: [O,kh,kw,I]; x [1,H,W,I] ; out [1,OH,OW,O]
    _, H, W, I = x.shape
    _, OH, OW, O = oshape
    kh, kw = w.shape[1], w.shape[2]
    if p['pad'] == 0:  # SAME
        ph = max((H - 1) * p['sh'] + kh - OH, 0) // 2
        pw = max((W - 1) * p['sw'] + kw - OW, 0) // 2
    else:
        ph = pw = 0
    out = np.zeros((1, OH, OW, O), np.float64)
    for y in range(H):
        for xx in range(W):
            v = x[0, y, xx]  # [I]
            for i in range(kh):
                oy = y * p['sh'] + i - ph
                if oy < 0 or oy >= OH: continue
                for j in range(kw):
                    ox = xx * p['sw'] + j - pw
                    if ox < 0 or ox >= OW: continue
                    out[0, oy, ox] += w[:, i, j, :] @ v
    if bias is not None:
        out += bias
    return out.astype(np.float32)


# ---------------------------------------------------------------- binary
def write_bin(g, path):
    """LYRB format (little endian):
    magic 'LYRB' u32 version=1
    u32 ntensors; per tensor: u8 dtype(0 f32,1 i32,2 i8 grid) u8 ndim, u32 dims..., f32 scale, i32 zp,
        u8 has_const; if const: u32 count, f32 values (dequantized real values / int32 raw)
    u32 nvars; per var: u32 count, u32 ndim, dims, f32 values
    u32 input, u32 output
    u32 nops; per op: u8 opid, u8 nin, i32 ins..., u8 nout, i32 outs..., u32 nparams, i32/f32 params
    """
    f = open(path, 'wb')
    W = lambda fmt, *v: f.write(struct.pack('<' + fmt, *v))
    f.write(b'LYRB'); W('I', 1)
    W('I', len(g.tensors))
    for i, T in enumerate(g.tensors):
        dt = {'FLOAT32': 0, 'INT32': 1, 'INT8': 2}.get(T['type'], 3)
        shape = T['shape']
        W('BB', dt, len(shape)); [W('I', s) for s in shape]
        s = float(T['scale'][0]) if T['scale'] is not None else 0.0
        z = int(T['zp'][0]) if T['zp'] is not None else 0
        W('fi', s, z)
        if T['data'] is not None:
            if T['type'] == 'INT32' and T['scale'] is None:
                arr = np.asarray(T['data'], np.float32).reshape(-1)  # shapes, begin/end, axis
            else:
                arr = g.const(i).astype(np.float32).reshape(-1)
            W('BI', 1, arr.size); f.write(arr.astype('<f4').tobytes())
        else:
            W('B', 0)
    W('I', g.nvars)
    for v in g.var_init:
        W('II', v.size, v.ndim); [W('I', s) for s in v.shape]
        f.write(v.astype('<f4').reshape(-1).tobytes())
    W('II', g.inp, g.out)
    W('I', len(g.ops))
    for code, ins, outs, p in g.ops:
        W('B', OPS.index(code))
        if code in ('READ_VARIABLE', 'ASSIGN_VARIABLE'):
            ins = [g.var_of[ins[0]]] + ins[1:]
        W('B', len(ins)); [W('i', t) for t in ins]
        W('B', len(outs)); [W('i', t) for t in outs]
        if code in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
            params = [p['pad'], p['sw'], p['sh'], p['act'], p['dw'], p['dh'], p.get('mult', 1)]
        elif code == 'TRANSPOSE_CONV':
            params = [p['pad'], p['sw'], p['sh'], p['act']]
        elif code == 'LEAKY_RELU':
            params = [struct.unpack('<i', struct.pack('<f', p['alpha']))[0]]
        elif code == 'CONCATENATION':
            params = [p['axis'], p['act']]
        elif code in ('ADD', 'SUB'):
            params = [p['act']]
        elif code == 'STRIDED_SLICE':
            params = [p['bm'], p['em']]
        elif code == 'SPLIT':
            params = [p['n']]
        else:
            params = []
        W('I', len(params)); [W('i', v) for v in params]
    f.close()


if __name__ == '__main__':
    M = '/home/claude/lyra/lyra/model_coeffs/'
    for n in ('soundstream_encoder', 'lyragan'):
        g = Graph(M + n + '.tflite')
        write_bin(g, f'/home/claude/bench/{n}.lyrb')
        print(n, 'ops', len(g.ops), 'vars', g.nvars)
