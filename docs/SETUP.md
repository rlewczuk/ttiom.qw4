# Machine setup

One-time settings on the machine that runs the engine and the tests. Each needs root: the memlock limit (§ Locked-memory limit) also needs a fresh login session, and systemd-oomd (§ systemd-oomd) must be off for long test runs.

## Locked-memory limit (memlock)

The engine locks its Host Cache region in RAM (`memory.lock_host_variants`, on by default): Qwen4's 10,240 experts take ~16 GiB (17.11 GB) in `mxfp4` and ~32 GiB (34.23 GB) in `bfp8_b`, which `memory.cap_mib` `"auto"` keeps at or below `RLIMIT_MEMLOCK` (`docs/architecture.md` § 10.8). A limit too small for every Host Variant gives a smaller Host Cache, whose missing Host Variants are read from the SSD on demand (slower), and one below the Host Cache's reserve floors fails the start at step `memory`; an explicit `memory.cap_mib` above the limit fails the lock, `startup_failed` `layer_stack: host_cache: …` naming the region's bytes and `RLIMIT_MEMLOCK`, unless `memory.lock_host_variants=false` (nothing locked; without swap, as here, the region still stays in RAM). Set the limit to at least the largest cap you will lock (`ttb1` uses 56 GiB; 188 GiB / `197132288` KiB is shown in the steps below for a 192 GiB host).

Check the current limit, in KiB:

```
ulimit -l
```

### 1. Login sessions (PAM)

`/etc/security/limits.conf` and its drop-ins take the limit in KiB (GiB × 1,048,576; 188 GiB is `197132288`). Keep one drop-in for it: a later file in `limits.d` overrides an earlier one. Replace `rlew` with the user that runs the engine:

```
sudo tee /etc/security/limits.d/90-mlock.conf <<'EOF'
rlew  soft  memlock  197132288
rlew  hard  memlock  197132288
EOF
```

This applies to sessions that go through `pam_limits` (console and SSH logins, `sudo`, `su`, GDM).

### 2. systemd sessions

The desktop session, tmux started from it and `systemd --user` services can take their limit from systemd instead of PAM. Where they do, set the same limit as the default for both the system and the user manager:

```
sudo mkdir -p /etc/systemd/system.conf.d /etc/systemd/user.conf.d
printf '[Manager]\nDefaultLimitMEMLOCK=188G\n' | sudo tee /etc/systemd/system.conf.d/90-memlock.conf
printf '[Manager]\nDefaultLimitMEMLOCK=188G\n' | sudo tee /etc/systemd/user.conf.d/90-memlock.conf
sudo systemctl daemon-reexec
```

### 3. Start new sessions

Existing shells keep the old limit. Log out and back in (or reboot). A running tmux server also keeps it: stop it with `tmux kill-server` and start tmux again from the new login.

### 4. Check

```
ulimit -l        # prints the limit in KiB: 197132288 here
```

Then start the engine (`scripts/device-run --device --ram -- build/ttiom …`, see `README.md` § Quick start): its `memory_ledger` event shows the "auto" cap, min(the limit, MemAvailable − 8 GiB), with `cap_source` `rlimit_memlock` or `mem_available`, whichever binds (here MemAvailable: about 169.8 GiB on an idle machine, `mem_available`), and it serves; `ttiom-eval`'s `summary.json` reports `host.memlock_ok: true`.

To undo, remove the files above, run `sudo systemctl daemon-reexec` and log in again.

## systemd-oomd

systemd-oomd kills a whole user scope (the terminal or tmux session, with everything in it) when memory pressure stays over its limit. The `model` tests and engine read the ~41 GB Engram table and lock up to ~32 GiB of Host Cache (`bfp8_b`), both filling the page cache, so under reclaim oomd can kill a long test run (`scripts/fullcheck full`) even though the kernel has memory to reclaim; the kernel's own OOM killer does not act. Turn it off:

```
sudo systemctl stop systemd-oomd.service systemd-oomd.socket
sudo systemctl disable systemd-oomd.service systemd-oomd.socket
```

Check:

```
systemctl is-enabled systemd-oomd.service   # prints disabled
systemctl is-active systemd-oomd.service    # prints inactive
```

To undo, `sudo systemctl enable --now systemd-oomd.service`.
