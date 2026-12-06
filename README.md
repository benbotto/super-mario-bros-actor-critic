# Super Mario Bros. Actor Critic

An actor critic agent for Super Mario Bros.

### Bring your own ROM file

Add the ROM for Super Mario Bros. to
`custom-integrations/SuperMarioBros-Nes-v0/rom.nes`.

### Custom Stable Retro Integration

A Super Mario Bros. integration is included in
[Stable Retro](https://stable-retro.farama.org/), but this implementation uses
some custom data for the `done` condition and `reward`.

1. When `Player "float" State == 3` (sliding down flag), `done` is set and
an extra reward is added.
2. When lives decrease by 1, `done` is set and a negative reward is added.
3. When `Player "state" == 11` (dying), `done` is set.
4. When the `Player vertical position > 2` (in a pit), `done` is set and a
negative reward is added.
5. The default reward of `1` is kept for scrolling the screen right.

There is a RAM map for Super Mario Bros.,
[here](https://datacrystal.tcrf.net/wiki/Super_Mario_Bros./RAM_map).

`gym-retro-integration`, an optional part of
[Stable Retro](https://github.com/Farama-Foundation/stable-retro), was used to
verify the addresses and write the
[`custom-integrations/data.json`](custom-integrations/data.json) and
[`custom-integrations/scenario.json`](custom-integrations/scenario.json)
files. (See Stable Retro's
[Game Integration](https://stable-retro.farama.org/integration/) page.)

```
sudo apt install build-essential cmake git zlib1g-dev pkg-config capnproto \
  libcapnp-dev qtbase5-dev libqt5opengl5-dev libgl-dev mesa-common-dev \
  libglu1-mesa-dev
git clone https://github.com/farama-foundation/stable-retro.git
cd stable-retro
mkdir build
cd build
cmake .. -DBUILD_UI=ON
make -j12
./gym-retro-integration
```

