DTYPES = ["float16", "bfloat16"]

# Sequence lengths matching the README table (powers of 4, plus common ViT sizes).
TOKEN_SIZES = [196, 512, 1024, 4096, 16384, 65536]

BATCH_SIZES = [1, 4, 8, 16]

HEAD_CONFIGS = [
    {"heads": 8,  "head_dim": 64},
    {"heads": 16, "head_dim": 128},
    {"heads": 32, "head_dim": 128},
]

DEFAULT_WARMUP = 25
DEFAULT_ITERS  = 100
