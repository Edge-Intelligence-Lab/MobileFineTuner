#include <stdio.h>
#include <time.h>
#include <string.h>

int main(int argc, char** argv) {
    struct timespec wall, monotonic;
    if (clock_gettime(CLOCK_REALTIME, &wall) || clock_gettime(CLOCK_MONOTONIC, &monotonic)) return 1;
    if (argc > 1) {
        struct timespec boot;
        if (clock_gettime(CLOCK_BOOTTIME, &boot)) return 1;
        if (strcmp(argv[1], "--boottime") == 0) {
            printf("%lld\n", (long long)boot.tv_sec * 1000 + boot.tv_nsec / 1000000);
            return 0;
        }
        printf("%lld,%lld\n", (long long)monotonic.tv_sec * 1000 + monotonic.tv_nsec / 1000000,
               (long long)boot.tv_sec * 1000 + boot.tv_nsec / 1000000);
        return 0;
    }
    printf("%lld,%lld\n", (long long)wall.tv_sec * 1000 + wall.tv_nsec / 1000000,
           (long long)monotonic.tv_sec * 1000 + monotonic.tv_nsec / 1000000);
    return 0;
}
