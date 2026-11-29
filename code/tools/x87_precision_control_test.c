/* Does this CPU (or x86 emulator) honor x87 precision control PC=24?
 * TMNF-C assumes the game runs with PC=24 (set by Direct3D), so every x87
 * result is rounded to a 24-bit significand. Build: i686-w64-mingw32-gcc -O0 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void set_cw(uint16_t cw) { __asm__ volatile("fldcw %0" : : "m"(cw)); }
static uint16_t get_cw(void) { uint16_t cw; __asm__ volatile("fnstcw %0" : "=m"(cw)); return cw; }

static double x87_div(double a, double b) {
	double r;
	__asm__ volatile("fldl %1\n\tfdivl %2\n\tfstpl %0" : "=m"(r) : "m"(a), "m"(b));
	return r;
}
static double x87_add3(double a, double b, double c) { /* (a+b)-c with cancellation */
	double r;
	__asm__ volatile("fldl %1\n\tfaddl %2\n\tfsubl %3\n\tfstpl %0" : "=m"(r) : "m"(a), "m"(b), "m"(c));
	return r;
}
static double x87_sqrt(double a) { double r; __asm__ volatile("fldl %1\n\tfsqrt\n\tfstpl %0" : "=m"(r) : "m"(a)); return r; }
static double x87_sin(double a) { double r; __asm__ volatile("fldl %1\n\tfsin\n\tfstpl %0" : "=m"(r) : "m"(a)); return r; }

static int is_float_exact(double d) { return (double)(float)d == d; }
static uint64_t bits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static void run(const char *label, uint16_t cw) {
	set_cw(cw);
	double third = x87_div(1.0, 3.0);
	double cancel = x87_add3(1.0, 1e-4, 1.0);
	double root = x87_sqrt(2.0);
	double s = x87_sin(0.5);
	set_cw(0x037f);
	printf("%s (cw=0x%04x):\n", label, cw);
	printf("  1/3      = %016llx  rounded-to-24-bit: %s\n", (unsigned long long)bits(third), is_float_exact(third) ? "yes" : "NO");
	printf("  1+1e-4-1 = %.17g  rounded-to-24-bit: %s\n", cancel, is_float_exact(cancel) ? "yes" : "NO");
	printf("  sqrt(2)  = %016llx  rounded-to-24-bit: %s\n", (unsigned long long)bits(root), is_float_exact(root) ? "yes" : "NO");
	printf("  sin(0.5) = %016llx  rounded-to-24-bit: %s  (float sin %a vs got %a)\n",
	       (unsigned long long)bits(s), is_float_exact(s) ? "yes" : "NO", (double)(float)sin(0.5), s);
}

int main(void) {
	printf("default cw=0x%04x\n", get_cw());
	run("PC=24 (single)", 0x007f);   /* precision bits 00 = 24-bit */
	run("PC=53 (double)", 0x027f);
	run("PC=64 (extended)", 0x037f);
	return 0;
}
