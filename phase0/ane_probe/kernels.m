// kernels.m -- MIL generators for the ANE probe.  Structure follows the dynamic-weight MIL in
// maderix/ANE (packed [1,IC,1,S+OC] input, slice_by_size act/weights, matmul) and the fp16
// 1x1-conv MIL used for baked weights.  See kernels.h for the tensor contracts.
#import "kernels.h"

const char *AKKindName(AKKind kind) {
    switch (kind) {
        case AKKindBakedConv: return "baked_conv1x1";
        case AKKindDynMatmul: return "dynamic_packed_matmul";
        case AKKindDynConv: return "dynamic_packed_conv";
        case AKKindStateConv: return "state_read_state_conv";
    }
    return "unknown";
}

static NSString *const kHeader =
    @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
    @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
    @"{\"coremltools-version\", \"9.0\"}})]\n{\n";

static NSString *convTail(int oc, int width, NSString *weightName, NSString *nonce) {
    return [NSString stringWithFormat:
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, "
        @"weight=%@, x=%@)[name=string(\"conv_%@\")];\n  } -> (y);\n}\n",
        oc, width, weightName, @"ACT", nonce];
}

NSString *AKMil(AKKind kind, int ic, int oc, int width, NSString *nonce) {
    NSMutableString *m = [NSMutableString stringWithString:kHeader];
    if (kind == AKKindStateConv) {
        [m appendFormat:@"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x, state tensor<fp16, [%d, %d, 1, 1]> w) {\n", ic, width, oc, ic];
        [m appendFormat:@"    tensor<fp16, [%d, %d, 1, 1]> wr = read_state(input=w)[name=string(\"wr\")];\n", oc, ic];
        NSString *tail = convTail(oc, width, @"wr", nonce);
        [m appendString:[tail stringByReplacingOccurrencesOfString:@"ACT" withString:@"x"]];
        return m;
    }
    if (kind == AKKindBakedConv) {
        [m appendFormat:@"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", ic, width];
        [m appendFormat:@"    tensor<fp16, [%d, %d, 1, 1]> w = const()[name=string(\"w\"), val=tensor<fp16, [%d, %d, 1, 1]>"
                        @"(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n",
                        oc, ic, oc, ic];
        NSString *tail = convTail(oc, width, @"w", nonce);
        [m appendString:[tail stringByReplacingOccurrencesOfString:@"ACT" withString:@"x"]];
        return m;
    }
    int sp = width + oc;
    [m appendFormat:@"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", ic, sp];
    [m appendFormat:@"    tensor<int32, [4]> ab = const()[name=string(\"ab\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
                    @"    tensor<int32, [4]> as = const()[name=string(\"as\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
                    @"    tensor<fp16, [1, %d, 1, %d]> act = slice_by_size(x=x, begin=ab, size=as)[name=string(\"act\")];\n",
                    ic, width, ic, width];
    [m appendFormat:@"    tensor<int32, [4]> wb = const()[name=string(\"wb\"), val=tensor<int32, [4]>([0,0,0,%d])];\n"
                    @"    tensor<int32, [4]> ws = const()[name=string(\"ws\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
                    @"    tensor<fp16, [1, %d, 1, %d]> wt = slice_by_size(x=x, begin=wb, size=ws)[name=string(\"wt\")];\n",
                    width, ic, oc, ic, oc];
    if (kind == AKKindDynMatmul) {
        [m appendFormat:@"    tensor<int32, [4]> ra = const()[name=string(\"ra\"), val=tensor<int32, [4]>([1,1,%d,%d])];\n"
                        @"    tensor<fp16, [1, 1, %d, %d]> a2 = reshape(shape=ra, x=act)[name=string(\"a2\")];\n"
                        @"    tensor<int32, [4]> rw = const()[name=string(\"rw\"), val=tensor<int32, [4]>([1,1,%d,%d])];\n"
                        @"    tensor<fp16, [1, 1, %d, %d]> w2 = reshape(shape=rw, x=wt)[name=string(\"w2\")];\n",
                        ic, width, ic, width, ic, oc, ic, oc];
        [m appendFormat:@"    bool bt = const()[name=string(\"bt\"), val=bool(true)];\n"
                        @"    bool bf = const()[name=string(\"bf\"), val=bool(false)];\n"
                        @"    tensor<fp16, [1, 1, %d, %d]> mm = matmul(transpose_x=bt, transpose_y=bf, x=w2, y=a2)[name=string(\"mm_%@\")];\n"
                        @"    tensor<int32, [4]> ro = const()[name=string(\"ro\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
                        @"    tensor<fp16, [1, %d, 1, %d]> y = reshape(shape=ro, x=mm)[name=string(\"y\")];\n  } -> (y);\n}\n",
                        oc, width, nonce, oc, width, oc, width];
        return m;
    }
    [m appendFormat:@"    tensor<int32, [4]> pw = const()[name=string(\"pw\"), val=tensor<int32, [4]>([3,1,2,0])];\n"
                    @"    tensor<fp16, [%d, %d, 1, 1]> w4 = transpose(perm=pw, x=wt)[name=string(\"w4\")];\n", oc, ic];
    NSString *tail = convTail(oc, width, @"w4", nonce);
    [m appendString:[tail stringByReplacingOccurrencesOfString:@"ACT" withString:@"act"]];
    return m;
}

NSData *AKWeightBlob(const _Float16 *w, size_t n) {
    size_t total = 128 + n * 2;
    NSMutableData *d = [NSMutableData dataWithLength:total];
    uint8_t *b = d.mutableBytes;
    b[0] = 1; b[4] = 2;
    b[64] = 0xEF; b[65] = 0xBE; b[66] = 0xAD; b[67] = 0xDE; b[68] = 1;
    *(uint32_t *)(b + 72) = (uint32_t)(n * 2);
    *(uint32_t *)(b + 80) = 128;
    memcpy(b + 128, w, n * 2);
    return d;
}
