# vuer-yam-lift

A CPU MuJoCo environment provider for the I2RT YAM cube-lift task. Task data is
distributed through DreamLake and loaded at registration time. [YAM Cube Lift bundle](https://dreamlake.ai/fortyfive/bundles/yam-cube-lift)

Install the provider in the consuming Python environment. Install the GitHub
release of the Vuer Env interface on the same command line if needed.

```sh
python -m pip install 'vuer-env @ git+https://github.com/fortyfive-labs/vuer-env.git@v0.1.3' .
```

Pull the task from DreamLake using the selector for the bundled backend. With
Vuer Lab installed in the same environment, give the materialized directory
to `vuer-lab --bundle`.

```sh
dl bundle pull 'fortyfive/yam-cube-lift@v0.2.0#lift:vuer-env' -o ./yam
vuer-lab --bundle ./yam --task lift envs
```

Version 2 of the task publishes separate 29-value actor and critic groups.
The actor sees observation noise during training. The critic receives the
same measurements without added noise. Existing array-based checkpoints use
the previous bundle version.

The provider uses the MIT license. The YAM robot data and its third-party
license notices are distributed with the bundle.
