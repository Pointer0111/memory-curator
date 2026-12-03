import time


def rx():
    tot = 0
    for line in open("/proc/net/dev"):
        parts = line.split(":")
        if len(parts) != 2:
            continue
        name = parts[0].strip()
        if name == "lo":
            continue
        tot += int(parts[1].split()[0])
    return tot


a = rx()
time.sleep(12)
b = rx()
print(f"rx_bytes_12s: {b - a}  ({(b - a) / 12 / 1024 / 1024:.2f} MB/s)")
