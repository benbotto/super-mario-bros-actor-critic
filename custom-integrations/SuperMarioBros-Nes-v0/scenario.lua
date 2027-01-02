-- Pixels in a tile.
local TILE_SIZE = 16
-- Number of frames per second.
local ONE_SEC = 60

-- ============================================================================
-- Persistent Episode State
-- ============================================================================
local state = {
  initialized = false,
  max_x = 0,
  last_stomp_x = 0,
  stagnant_x = 0,
  stagnant_frames = 0,
  total_stagnant_frames = 0,
  terminated = false,
  prev = {
    time = 0,
    score = 0,
    coins = 0,
    powerup = 0,
    lives = 0,
    world = 0,
    level = 0,
  },
}

-- ============================================================================
-- RAM Readers & Game State Predicates
-- ============================================================================
local function get_x()
  return data.xscrollHi * 256 + data.xscrollLo
end

local function get_score()
  return (
    data.score_100k * 100000 +
    data.score_10k * 10000 +
    data.score_1k * 1000 +
    data.score_100 * 100 +
    data.score_10 * 10
  )
end

local function get_powerup_level()
  return math.min(data.status, 2)
end

local function is_dying_or_dead()
  -- state (0x000E): 0x06 = dead, 0x0B = dying
  -- vertical_screen_pos (0x00B5): > 1 = falling below screen into a pit
  if data.state == 0x06 or data.state == 0x0B or data.vertical_screen_pos > 1 then
    return true
  end
  return data.lives < state.prev.lives
end

local function is_level_complete()
  -- 0x04/0x05 = flagpole, 0x20 = fanfare music, game_mode 2 = castle axe
  return data.state == 0x04
    or data.state == 0x05
    or data.event_music == 0x20
    or data.game_mode == 2
end

local function is_warp()
  -- level (0x075C) is 0-indexed (3 = x-4 castle).
  return data.world > state.prev.world and state.prev.level ~= 3
end

-- ============================================================================
-- Per-Frame Context & State Synchronization
-- ============================================================================
local function sync_state(curr)
  if not state.initialized then
    state.initialized = true
    state.max_x = curr.x
    state.last_stomp_x = curr.x - TILE_SIZE * 2
    state.stagnant_x = curr.x
    state.stagnant_frames = 0
    state.total_stagnant_frames = 0
    state.prev = {
      time = curr.time,
      score = curr.score,
      coins = curr.coins,
      powerup = curr.powerup,
      lives = curr.lives,
      world = curr.world,
      level = curr.level,
    }
    return false
  end

  -- Handle area transitions by resetting x frontiers.
  if curr.in_transition and curr.x < state.max_x - TILE_SIZE * 2 then
    state.max_x = curr.x
    state.last_stomp_x = curr.x - TILE_SIZE * 2
    state.stagnant_x = curr.x
  end

  return true
end

local function build_frame_context()
  local x = get_x()
  local score = get_score()
  local powerup = get_powerup_level()
  local d_coins = data.coins - state.prev.coins
  if d_coins < -50 then
    d_coins = d_coins + 100
  end

  local d_score = score - state.prev.score
  local gained_powerup = powerup > state.prev.powerup

  return {
    x = x,
    time = data.time,
    score = score,
    coins = data.coins,
    powerup = powerup,
    lives = data.lives,
    world = data.world,
    level = data.level,
    d_coins = d_coins,
    is_grounded = data.vertical_screen_pos == 1 and data.float == 0,
    is_swimming = data.swimming == 1,
    -- (0x08 is normal, 0x00 = area load, 0x02/0x03/0x07 = pipe entry/exit, etc.).
    in_transition = data.state ~= 0x08 and not is_dying_or_dead(),
    -- Coin=200, mushroom=1000, hence the coins/powerup checks.
    stomped_enemy = d_score >= 100 and d_coins == 0 and not gained_powerup,
  }
end

-- ============================================================================
-- Individual Reward Components
-- ============================================================================
local function calc_progress_reward(ctx)
  local dx = ctx.x - state.max_x
  if dx <= 0 then
    return 0
  end

  -- When swimming forward progress is rewarded; otherwise, when Mario jumps,
  -- this reward is escrowed until he lands on the ground or on an enemy. (This
  -- case prevents Mario from learning that jumping off a cliff is a better
  -- reward than jumping up onto a cliff and potentially colliding with koopas.)
  -- No reward when x velocity is 0 (standing still on a left-right lift).
  local can_credit = ctx.is_swimming
    or ((ctx.is_grounded or ctx.stomped_enemy) and data.x_vel > 0)

  if not can_credit then
    return 0
  end

  state.max_x = ctx.x
  if dx >= 300 then
    -- Ignore pipe warps.
    return 0
  end

  -- Max distance is about 242px, hence the scaling.
  return dx / 4.0
end

local function calc_coin_reward(ctx)
  if ctx.d_coins > 0 and state.stagnant_frames < ONE_SEC then
    return ctx.d_coins * 0.5
  end
  return 0
end

local function calc_stomp_reward(ctx)
  -- Gated on advancing > 2 tiles past the last stomp to prevent shell farming
  -- between pipes/on stairs.
  if ctx.stomped_enemy and ctx.x >= state.last_stomp_x + TILE_SIZE * 2 then
    state.last_stomp_x = ctx.x
    return 0.5
  end
  return 0
end

local function calc_terminal_reward(ctx, r_progress)
  -- Don't return terminal reward multiple times (FrameSkip env).
  if state.terminated then
    return 0
  end

  -- Got the flag or the axe past Bowser.
  if is_level_complete() then
    state.terminated = true
    return 50.0
  end

  -- Terminal flag on warp zone, e.g. the three pipes at the end of 1-2.
  if is_warp() then
    state.terminated = true
    return 0
  end

  -- If Mario hasn't moved a single tile, then he's stagnant and the episode
  -- will be terminated after some time.
  if ctx.in_transition or math.abs(ctx.x - state.stagnant_x) >= TILE_SIZE then
    state.stagnant_x = ctx.x
    state.stagnant_frames = 0
  else
    state.stagnant_frames = state.stagnant_frames + 1
  end

  -- Even if exploring, after a long time without advancing max_x terminate the
  -- episode.
  if ctx.in_transition or r_progress > 0 then
    state.total_stagnant_frames = 0
  else
    state.total_stagnant_frames = state.total_stagnant_frames + 1
  end

  if is_dying_or_dead() or
    state.stagnant_frames >= ONE_SEC * 5 or
    state.total_stagnant_frames >= ONE_SEC * 10 then
    state.terminated = true
    return -25.0
  end
  return 0
end

-- ============================================================================
-- Main Retro Entry Points
-- ============================================================================
function reward()
  local ctx = build_frame_context()
  if not sync_state(ctx) then
    return 0
  end

  local r_progress = calc_progress_reward(ctx)
  local r_coin = calc_coin_reward(ctx)
  local r_stomp = calc_stomp_reward(ctx)
  local r_time = -0.1
  local r_terminal = calc_terminal_reward(ctx, r_progress)

  -- Snapshot previous frame values.
  state.prev.time = ctx.time
  state.prev.score = ctx.score
  state.prev.coins = ctx.coins
  state.prev.powerup = ctx.powerup
  state.prev.lives = ctx.lives
  state.prev.world = ctx.world
  state.prev.level = ctx.level

  return r_progress + r_coin + r_stomp + r_time + r_terminal
end

function done()
  return state.terminated
end
