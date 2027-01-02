-- Unit tests for scenario.lua
-- Run with: lua scenario_test.lua [path/to/scenario.lua] or pytest.

local script_path = arg[1] or 'scenario.lua'

-- Loads a fresh, isolated instance of scenario.lua with its own `data` table.
local function create_env(path)
  local env = {
    data = {
      xscrollHi = 0,
      xscrollLo = 40,
      x_vel = 0,
      status = 0,
      state = 0x08,
      vertical_screen_pos = 1,
      float = 0,
      swimming = 0,
      event_music = 0,
      game_mode = 1,
      world = 0,
      level = 0,
      lives = 2,
      time = 400,
      coins = 0,
      score_100k = 0,
      score_10k = 0,
      score_1k = 0,
      score_100 = 0,
      score_10 = 0,
    },
    math = math,
    pairs = pairs,
    ipairs = ipairs,
    tostring = tostring,
    tonumber = tonumber,
    print = print,
  }
  env._G = env

  local chunk, err = loadfile(path, 't', env)
  assert(chunk, 'Failed to load ' .. path .. ': ' .. tostring(err))
  chunk()
  return env
end

local function set_x(env, x)
  env.data.xscrollHi = math.floor(x / 256)
  env.data.xscrollLo = x % 256
end

local function set_score(env, score)
  env.data.score_100k = math.floor(score / 100000) % 10
  env.data.score_10k = math.floor(score / 10000) % 10
  env.data.score_1k = math.floor(score / 1000) % 10
  env.data.score_100 = math.floor(score / 100) % 10
  env.data.score_10 = math.floor(score / 10) % 10
end

local function assert_close(actual, expected, msg)
  local eps = 1e-6
  if math.abs(actual - expected) > eps then
    error(
      string.format('%s: expected %.6f, got %.6f', msg or 'Assertion failed', expected, actual),
      2
    )
  end
end

local function assert_eq(actual, expected, msg)
  if actual ~= expected then
    error(
      string.format('%s: expected %s, got %s', msg or 'Assertion failed', tostring(expected), tostring(actual)),
      2
    )
  end
end

local tests = {}

-- First frame initializes baselines and returns 0.
function tests.test_initial_frame_returns_zero()
  local env = create_env(script_path)
  set_x(env, 40)
  assert_close(env.reward(), 0.0, 'First frame reward')
  assert_eq(env.done(), false, 'First frame done')
end

-- Grounded horizontal progress pays dx / 4.0 - 0.1 time penalty.
function tests.test_grounded_progress_and_moving_lift()
  local env = create_env(script_path)
  set_x(env, 40)
  env.reward()

  -- Moving right on ground with x_vel > 0 (+20 px -> +5.0 - 0.1 = 4.9).
  set_x(env, 60)
  env.data.x_vel = 24
  assert_close(env.reward(), 4.9, 'Grounded run right')

  -- Standing on a moving lift (x increases, but x_vel == 0 -> no progress
  -- reward, and max_x doesn't increase).
  set_x(env, 80)
  env.data.x_vel = 0
  assert_close(env.reward(), -0.1, 'Passive moving lift')

  -- Running right after lift catches up to new max_x (60 -> 92 = +32 px -> +8.0 - 0.1).
  set_x(env, 92)
  env.data.x_vel = 24
  assert_close(env.reward(), 7.9, 'Run after lift')
end

-- Airborne progress is escrowed until landing on ground or enemy.
function tests.test_escrowed_jump_progress()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  -- Frame 1: Airborne moving right (+30 px, float == 1 -> escrowed, pays -0.1).
  set_x(env, 130)
  env.data.float = 1
  env.data.x_vel = 24
  assert_close(env.reward(), -0.1, 'Mid-air jump frame 1')

  -- Frame 2: Still airborne (+30 more px -> total 60 px escrowed, pays -0.1).
  set_x(env, 160)
  assert_close(env.reward(), -0.1, 'Mid-air jump frame 2')

  -- Frame 3: Lands on ground (+20 more px -> total 80 px released: 80/4 - 0.1 = 19.9).
  set_x(env, 180)
  env.data.float = 0
  assert_close(env.reward(), 19.9, 'Landing releases escrowed progress')
end

-- Swimming pays progress immediately without waiting to land.
function tests.test_swimming_progress()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  env.data.swimming = 1
  env.data.float = 1
  env.data.x_vel = 0
  set_x(env, 116)
  assert_close(env.reward(), 3.9, 'Swimming progress (16/4 - 0.1)')
end

-- Pipe warp (> 300 px) updates max_x without paying progress reward.
function tests.test_pipe_warp_progress_ignored()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  set_x(env, 450)
  env.data.x_vel = 10
  assert_close(env.reward(), -0.1, 'Large jump >= 300px ignored')

  -- Subsequent step from 450 pays normally (450 -> 458 = +8px -> 2.0 - 0.1).
  set_x(env, 458)
  assert_close(env.reward(), 1.9, 'Progress after pipe warp')
end

-- Coin reward pays d_coins / 2 and handles 100-coin wraparound.
function tests.test_coins_and_wraparound()
  local env = create_env(script_path)
  env.data.coins = 98
  env.reward()

  -- Collect 1 coin (98 -> 99): +0.5 - 0.1 = 0.4
  env.data.coins = 99
  assert_close(env.reward(), 0.4, 'Single coin')

  -- Collect 3 more coins wrapping 99 -> 2 (+3 coins -> +1.5 - 0.1 = 1.4).
  env.data.coins = 2
  assert_close(env.reward(), 1.4, 'Coin 100-wraparound')

  -- No coin reward after stagnation (60 frames) so Mario doesn't linger under
  -- coin boxes.
  set_x(env, 100)
  env.data.x_vel = 1
  env.reward()
  for _ = 1, 60 do
    assert_close(env.reward(), -0.1, 'Stagnant frame')
  end
  env.data.coins = 3
  assert_close(env.reward(), -0.1, 'No coin reward on stagnation')
end

-- Enemy stomp pays +0.5 once, blocks shell farming < 32px, ignores
-- bricks/coins/powerups.
function tests.test_enemy_stomp_spacing_and_filters()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  -- Brick break (+50 pts) -> ignored (-0.1).
  set_score(env, 50)
  assert_close(env.reward(), -0.1, 'Brick break ignored')

  -- Coin pickup (+200 pts + 1 coin) -> coin reward only (0.5 - 0.1 = 0.4).
  env.data.coins = 1
  set_score(env, 250)
  assert_close(env.reward(), 0.4, 'Coin score ignored for stomp')

  -- Powerup pickup (+1000 pts + status 0 -> 1) -> ignored (-0.1).
  env.data.status = 1
  set_score(env, 1250)
  assert_close(env.reward(), -0.1, 'Powerup score ignored for stomp')

  -- First enemy stomp at x = 100 (+100 pts) -> +0.5 - 0.1 = 0.4
  set_score(env, 1350)
  assert_close(env.reward(), 0.4, 'First enemy stomp')

  -- Second stomp at x = 120 (< 100 + 32) -> shell farming blocked (-0.1).
  set_x(env, 120)
  env.data.float = 1
  set_score(env, 1550)
  assert_close(env.reward(), -0.1, 'Shell farming < 32px blocked')

  -- Third stomp at x = 132 (>= 100 + 32) while airborne -> +0.5 + escrowed dx (32/4=8.0) - 0.1 = 8.4
  set_x(env, 132)
  env.data.x_vel = 24
  set_score(env, 1950)
  assert_close(env.reward(), 8.4, 'Stomp >= 32px releases stomp + escrowed progress')
end

-- Area transitions (state ~= 0x08) pause stagnation and reset backward x.
function tests.test_area_transition_resets_stagnation_and_x()
  local env = create_env(script_path)
  set_x(env, 500)
  env.reward()

  -- Accumulate 200 stagnant frames.
  for _ = 1, 200 do
    assert_close(env.reward(), -0.1, 'Stagnant frame')
  end
  assert_eq(env.done(), false, 'Not done at 200 stagnant frames')

  -- Enter black-screen area transition (state = 0x00) and x resets to 40.
  env.data.state = 0x00
  set_x(env, 40)
  assert_close(env.reward(), -0.1, 'Area transition frame')
  assert_eq(env.done(), false, 'Transition resets stagnation')

  -- Return to normal gameplay (state = 0x08) and advance from new x = 40 -> 48
  env.data.state = 0x08
  set_x(env, 48)
  env.data.x_vel = 24
  assert_close(env.reward(), 1.9, 'Progress from new exit x')
end

-- 300 stagnant frames trigger -25 death penalty and done() == true.
function tests.test_stagnation_timeout_terminates()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  for i = 1, 299 do
    assert_close(env.reward(), -0.1, 'Frame ' .. i)
    assert_eq(env.done(), false, 'Not done before 300')
  end

  -- Frame 300 triggers -25.0 - 0.1 = -25.1 even though there's a 15px move
  -- (less than one tile back-up).
  set_x(env, 85)
  assert_close(env.reward(), -25.1, '300th stagnant frame penalty')
  assert_eq(env.done(), true, 'Done at 300 stagnant frames')
end

-- No stagnant timeout if Mario moves a tile.
function tests.test_no_stagnation_during_exploration()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  for i = 1, 299 do
    assert_close(env.reward(), -0.1, 'Frame ' .. i)
    assert_eq(env.done(), false, 'Not done before 300')
  end

  -- Move exactly one tile back--no timeout.
  set_x(env, 84)
  assert_close(env.reward(), -0.1, 'No stagnation penalty')
end

-- Long-term stagnation.
function tests.test_long_term_stagnation()
  local env = create_env(script_path)
  set_x(env, 100)
  env.reward()

  for i = 1, 599 do
    -- Move back and forth between 84 and 100, one tile back and forth without
    -- advancing max_x.
    set_x(env, i % 2 == 0 and 84 or 100)
    assert_close(env.reward(), -0.1, 'Frame ' .. i)
    assert_eq(env.done(), false, 'Not done before 1200')
  end

  assert_close(env.reward(), -25.1, 'Stagnation penalty')
end

-- Death, flagpole, castle axe, and warp termination checks.
function tests.test_terminal_conditions()
  -- Pit death
  local env_pit = create_env(script_path)
  env_pit.reward()
  env_pit.data.vertical_screen_pos = 2
  assert_close(env_pit.reward(), -25.1, 'Pit death penalty')
  assert_eq(env_pit.done(), true, 'Pit death done')

  -- Flagpole completion.
  local env_flag = create_env(script_path)
  env_flag.reward()
  env_flag.data.state = 0x04
  assert_close(env_flag.reward(), 49.9, 'Flagpole reward (50 - 0.1)')
  assert_eq(env_flag.done(), true, 'Flagpole done')

  -- Castle axe completion.
  local env_castle = create_env(script_path)
  env_castle.reward()
  env_castle.data.game_mode = 2
  assert_close(env_castle.reward(), 49.9, 'Castle axe reward (50 - 0.1)')
  assert_eq(env_castle.done(), true, 'Castle axe done')

  -- Warp zone (world increments from non-castle level 1 -> 1-2 warp).
  local env_warp = create_env(script_path)
  env_warp.data.world = 0
  env_warp.data.level = 1
  env_warp.reward()
  env_warp.data.world = 3
  env_warp.data.level = 0
  env_warp.reward()
  assert_eq(env_warp.done(), true, 'Warp terminates episode')

  -- Normal castle world transition (level == 3 -> next world) is NOT a warp.
  local env_next_world = create_env(script_path)
  env_next_world.data.world = 0
  env_next_world.data.level = 3
  env_next_world.reward()
  env_next_world.data.world = 1
  env_next_world.data.level = 0
  env_warp.reward()
  assert_eq(env_next_world.done(), false, 'Castle world advance is not a warp')
end

-- Run all tests.
local passed = 0
for name, fn in pairs(tests) do
  fn()
  passed = passed + 1
  print('[PASS] ' .. name)
end
print(string.format('\nAll %d Lua unit tests passed for %s!', passed, script_path))
