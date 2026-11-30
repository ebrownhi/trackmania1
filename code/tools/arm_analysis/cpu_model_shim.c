/* Link shim for zig cc: libgcc's CPU feature table used by __builtin_cpu_supports.
 * All-zero => no AVX2/AVX-512 => TMNF-C takes its scalar collision path. */
struct __processor_model {
	unsigned int __cpu_vendor;
	unsigned int __cpu_type;
	unsigned int __cpu_subtype;
	unsigned int __cpu_features[1];
} __cpu_model;
unsigned int __cpu_features2[4];
int __cpu_indicator_init(void) { return 0; }
