# Preemptible training runs

Training jobs run on preemptible machines and are restarted from their last checkpoint:

```
python3 train.py --config config.json --steps 300 --save ckpt.json                    # uninterrupted
python3 train.py --config config.json --steps 130 --save ckpt.json                    # preempted at 130
python3 train.py --config config.json --steps 300 --resume ckpt.json --save ckpt.json  # restarted
```

The two ways must end with the same weights. They don't: restarted runs come out different, and their
loss spikes right after each restart.
