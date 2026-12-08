#ifndef M1MOE_BITPLANE_IO_WITNESS_MIDPOINT_H
#define M1MOE_BITPLANE_IO_WITNESS_MIDPOINT_H

/* Independent scalar reference from the ORIGINAL native Q4 fixture planes.
 * FORMAT.md §§3,6: group64 affine, interleaved gate/up rows. The midpoint
 * discards low bits in the original nibble, not in the candidate sidecar. */
typedef struct {
    const uint8_t *q;
    const uint8_t *scale, *bias;
    uint32_t rows, cols;
} original_matrix;

static original_matrix original_planes(fixture *f, uint32_t expert, const char *matrix,
                                       uint32_t rows, uint32_t cols) {
    char name[112];
    const char *suffixes[] = {"q","scale","bias"};
    const uint8_t *data[3];
    for (uint32_t p = 0; p < 3; ++p) {
        snprintf(name,sizeof name,"layers.0.experts.%u.%s.%s",expert,matrix,suffixes[p]);
        fixture_tensor_view v;
        const uint32_t width = p ? cols/64 : cols/2;
        require(fixture_tensor(f,name,&v) == FIXTURE_OK && v.tensor.dtype == (p ? Q4_DTYPE_F16 : Q4_DTYPE_U8) &&
                v.tensor.rank == 2 && v.tensor.shape[0] == rows && v.tensor.shape[1] == width,
                "invalid original expert plane %s",name);
        data[p] = v.data;
    }
    return (original_matrix){data[0],data[1],data[2],rows,cols};
}

static float read_half(const uint8_t *p) {
    _Float16 x;
    memcpy(&x,p,sizeof x);
    return (float)x;
}

static float original_dot(original_matrix w, uint32_t row, const float *x, bool midpoint) {
    double acc = 0;
    const size_t start = (size_t)row*w.cols;
    for (uint32_t g = 0; g < w.cols/64; ++g) {
        const size_t meta = (start/64+g)*2;
        const float scale = read_half(w.scale+meta), bias = read_half(w.bias+meta);
        const uint8_t *packed = w.q+start/2+g*32;
        for (uint32_t k = 0; k < 64; ++k) {
            const unsigned code = (packed[k/2] >> ((k&1)*4)) & 15;
            const float value = midpoint ? (code&12)+1.5f : (float)code;
            acc += (double)x[g*64+k]*fmaf(value,scale,bias);
        }
    }
    return (float)acc;
}

static void original_expert(fixture *f, moe_shape shape, uint32_t expert, const float *input,
                            bool midpoint, float *down_out) {
    const original_matrix gu = original_planes(f,expert,"gate_up",2*shape.intermediate,shape.hidden);
    const original_matrix down = original_planes(f,expert,"down",shape.hidden,shape.intermediate);
    float *activated = malloc(shape.intermediate*sizeof(*activated));
    require(activated != NULL,"allocating scalar expert intermediate");
    for (uint32_t row = 0; row < shape.intermediate; ++row) {
        const float gate = original_dot(gu,2*row,input,midpoint);
        const float up = original_dot(gu,2*row+1,input,midpoint);
        activated[row] = gate/(1+expf(-gate))*up;
    }
    for (uint32_t row = 0; row < down.rows; ++row) down_out[row] = original_dot(down,row,activated,midpoint);
    free(activated);
}
#endif
