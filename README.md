# Super Mario Bros. Actor Critic

An actor critic agent for Super Mario Bros.

### Bring your own ROM file

Add the ROM for Super Mario Bros. to
`custom-integrations/SuperMarioBros-Nes-v0/rom.nes`.

### Custom Stable Retro Integration

A Super Mario Bros. integration is included in
[Stable Retro](https://stable-retro.farama.org/), but this implementation uses
some custom data for the `done` condition and `reward`, which should match
[gym-super-mario-bros version 9.1.0](https://github.com/Kautenja/gym-super-mario-bros/blob/9.1.0/gym_super_mario_bros/smb_env.py#L564). (The
gym-super-mario-bros README says that rewards are clipped, but _get_reward
returns the unclipped rewards.)

See
[`custom-integrations/SuperMarioBros-Nes-v0/scenario.lua`](custom-integrations/SuperMarioBros-Nes-v0/scenario.lua)
for the `reward` and `done` implementation.

There is a RAM map for Super Mario Bros.,
[here](https://datacrystal.tcrf.net/wiki/Super_Mario_Bros./RAM_map).

`gym-retro-integration`, an optional part of
[Stable Retro](https://github.com/Farama-Foundation/stable-retro), was used to
verify the addresses and write the
[`custom-integrations/SuperMarioBros-Nes-v0/data.json`](custom-integrations/SuperMarioBros-Nes-v0/data.json)
file. (See Stable Retro's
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

