"""Fit one-dimensional calibrators in FP64 on an OpenCL GPU."""

import numpy as np

# Isotonic regression has a sequential stack. The stack's weights include ties.
# Platt's two-parameter Newton system fits in one workgroup with a local reduction.
_KERNELS = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void pava(int n, __global const double *x, __global const double *y,
                   __global int *count, __global double *total, __global double *fit) {
    int top = -1;
    for (int i = 0; i < n;) {
        int begin = i;
        double sum = 0;
        do { sum += y[i++]; } while (i < n && x[i] == x[begin]);
        ++top;
        count[top] = i - begin;
        total[top] = sum;
        while (top > 0 && total[top-1]*count[top] >= total[top]*count[top-1]) {
            total[top-1] += total[top];
            count[top-1] += count[top];
            --top;
        }
    }
    int pos = 0;
    for (int k = 0; k <= top; ++k) {
        double rate = total[k] / count[k];
        for (int i = 0; i < count[k]; ++i) fit[pos++] = rate;
    }
}

#define N 128
__kernel void platt(int n, __global const double *x, __global const double *y,
                    double hi, double lo, double initial, __global double *params) {
    int lane = get_local_id(0);
    __local double scratch[5][N];
    __local double a, b;
    __local int done;
    if (lane == 0) { a = 0; b = initial; done = 0; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int iter = 0; iter < 100; ++iter) {
        double ga=0, gb=0, aa=0, ab=0, bb=0;
        for (int i=lane; i<n; i+=N) {
            double u = x[i];
            double p = 1 / (1 + exp(-(a*u+b)));
            double err = p - (y[i] > 0 ? hi : lo);
            double w = p * (1-p);
            ga += err*u;
            gb += err;
            aa += w*u*u;
            ab += w*u;
            bb += w;
        }
        scratch[0][lane]=ga; scratch[1][lane]=gb; scratch[2][lane]=aa;
        scratch[3][lane]=ab; scratch[4][lane]=bb;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step=N/2; step>0; step/=2) {
            if (lane<step) {
                for (int j=0; j<5; ++j) scratch[j][lane]+=scratch[j][lane+step];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane==0) {
            ga=scratch[0][0]; gb=scratch[1][0];
            aa=scratch[2][0]; ab=scratch[3][0]; bb=scratch[4][0];
            double det=aa*bb-ab*ab;
            if (fmax(fabs(ga),fabs(gb)) <= 1e-12*n) {
                done=1;
            } else if (!(det>0)) {
                done=-1;
            } else {
                double da=(bb*ga-ab*gb)/det, db=(aa*gb-ab*ga)/det;
                double scale=fmax(1.0, fabs(da)+fabs(db));
                a-=da/scale;
                b-=db/scale;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }
    if (lane==0) { params[0]=a; params[1]=b; params[2]=done; }
}
"""


class GPUCalibrator:
    """No silent CPU fallback. Evaluation and replay need only NumPy."""

    def __init__(self):
        import pyopencl as cl

        devices = [
            d
            for platform in cl.get_platforms()
            for d in platform.get_devices(device_type=cl.device_type.GPU)
            if d.double_fp_config
        ]
        if not devices:
            raise RuntimeError("Calibration needs a GPU with FP64 OpenCL support")
        self.cl = cl
        self.ctx = cl.Context([devices[0]])
        self.queue = cl.CommandQueue(self.ctx)
        self.device = devices[0].name.strip()
        program = cl.Program(self.ctx, _KERNELS).build(cache_dir=False)
        self.pava = cl.Kernel(program, "pava")
        self.platt = cl.Kernel(program, "platt")

    def _input(self, array):
        flags = self.cl.mem_flags
        return self.cl.Buffer(
            self.ctx,
            flags.READ_ONLY | flags.COPY_HOST_PTR,
            hostbuf=np.ascontiguousarray(array, dtype=np.float64),
        )

    def _buffer(self, nbytes):
        return self.cl.Buffer(self.ctx, self.cl.mem_flags.READ_WRITE, nbytes)

    def fit(self, method, scores, labels):
        from fraud_detection.calibration import logit, platt_targets, validate

        scores, labels = validate(scores, labels)
        n = len(scores)
        if method == "isotonic":
            order = np.argsort(scores, kind="stable")
            x = scores[order]
            buf = self._buffer(n * 8)
            self.pava(
                self.queue,
                (1,),
                None,
                np.int32(n),
                self._input(x),
                self._input(labels[order]),
                self._buffer(n * 4),
                self._buffer(n * 8),
                buf,
            )
            fit = np.empty(n)
            self.cl.enqueue_copy(self.queue, fit, buf).wait()
            # Keep the two ends of each plateau for piecewise linear interpolation.
            edges = np.flatnonzero(np.diff(fit))
            take = np.unique(np.r_[0, edges, edges + 1, n - 1])
            take = take[np.r_[True, np.diff(x[take]) > 0]]
            return {"method": method, "x": x[take].tolist(), "p": fit[take].tolist()}
        if method != "platt":
            raise ValueError("Unknown calibration method")
        margin = logit(scores)
        center, scale = margin.mean(), margin.std()
        hi, lo = platt_targets(labels)
        initial = np.float64(logit(np.mean(np.where(labels, hi, lo))))
        if scale < 1e-12:
            return {"method": method, "slope": 0.0, "intercept": float(initial)}
        params = np.empty(3)
        buf = self._buffer(params.nbytes)
        self.platt(
            self.queue,
            (128,),
            (128,),
            np.int32(n),
            self._input((margin - center) / scale),
            self._input(labels),
            np.float64(hi),
            np.float64(lo),
            initial,
            buf,
        )
        self.cl.enqueue_copy(self.queue, params, buf).wait()
        if params[2] != 1 or not np.isfinite(params).all():
            raise ValueError("Platt optimization failed to converge")
        slope = float(params[0] / scale)
        return {"method": method, "slope": slope, "intercept": float(params[1] - center * slope)}
