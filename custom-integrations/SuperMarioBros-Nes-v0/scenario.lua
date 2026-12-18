local x_position_max = nil
local prev_time = nil
local prev_score = nil
local prev_coins = nil
local prev_powerup = nil
local prev_lives = nil
local prev_world = nil
local dead_penalized = false
local completion_rewarded = false
local stagnant_frames = 0

local function get_x()
  return (data.xscrollHi or 0) * 256 + (data.xscrollLo or 0)
end

local function get_powerup_level()
  -- status (0x0756): 0 = small, 1 = tall, >= 2 = fireball
  local status = data.status or 0
  if status > 2 then
    return 2
  end
  return status
end

local function is_dying_or_dead()
  -- state (0x000E): 0x06 = dead, 0x0B = dying
  -- vertical_screen_pos (0x00B5): > 1 = falling below screen into a pit
  local state = data.state or 0
  local vertical_screen_pos = data.vertical_screen_pos or 1
  if state == 0x06 or state == 0x0B or vertical_screen_pos > 1 then
    return true
  end
  if prev_lives ~= nil and (data.lives or 0) < prev_lives then
    return true
  end
  return false
end

local function is_flag_get()
  -- state (0x000E): 0x04 / 0x05 = flagpole slide & autowalk to castle
  -- event_music (0x00FC): 0x20 = level ending fanfare
  local state = data.state or 0
  local event_music = data.event_music or 0
  return state == 0x04 or state == 0x05 or event_music == 0x20
end

-- "warp" e.g. the pipes at the end of level 1-2.
function is_warp()
  local curr_world = data.world

  if prev_world ~= nil and curr_world > prev_world then
    -- Mario changed world via a pipe (state 3) rather than beating a castle.
    if data.state == 3 or data.level ~= 3 then
      return true
    end
  end
  return false
end

function reward()
  local curr_x = get_x()
  local curr_time = data.time or 0
  local curr_score = data.score or 0
  local curr_coins = data.coins or 0
  local curr_powerup = get_powerup_level()
  local curr_lives = data.lives or 0
  local curr_world = data.world or 0

  -- Initialize baselines on the first step.
  if x_position_max == nil then
    x_position_max = curr_x
    prev_time = curr_time
    prev_score = curr_score
    prev_coins = curr_coins
    prev_powerup = curr_powerup
    prev_lives = curr_lives
    prev_world = curr_world
    return 0
  end

  -- Progress reward: delta past max x, capped at 5 per step (for pipes).
  local progress_reward = 0
  local dx = curr_x - x_position_max
  if dx > 0 then
    x_position_max = curr_x
    progress_reward = math.min(dx, 5)
    stagnant_frames = 0
  else
    stagnant_frames = stagnant_frames + 1
  end

  -- Time penalty: -1 per clock tick, 0 otherwise.
  local time_penalty = curr_time - prev_time
  -- Ignore level-start timer reset.
  if time_penalty > 0 then
    time_penalty = 0
  end

  -- Score reward: positive score delta / 100.
  local score_reward = 0
  local d_score = curr_score - prev_score
  if d_score > 0 then
    score_reward = d_score / 100.0
  end

  -- Coin reward: coin delta * 5 (handles 100-coin wraparound).
  local coin_reward = 0
  local d_coins = curr_coins - prev_coins
  if d_coins < -50 then
    d_coins = d_coins + 100
  end
  if d_coins > 0 then
    coin_reward = d_coins * 5
  end

  -- Powerup reward: +5 on powerup gain, -5 on damage downgrade.
  local powerup_reward = (curr_powerup - prev_powerup) * 5

  -- Completion reward: +50 once upon reaching flagpole / Bowser.
  local completion_reward = 0
  if not completion_rewarded and is_flag_get() then
    completion_reward = 50
    completion_rewarded = true
  end

  -- Death penalty: -25 once upon dying.
  local death_penalty = 0
  if not dead_penalized and is_dying_or_dead() then
    death_penalty = -25
    dead_penalized = true
  end

  -- Penalty for stagnation: staying in the same location for ~3 seconds.
  local stagnation_penalty = 0
  if stagnant_frames >= 180 then
    stagnation_penalty = -0.1
  end

  prev_time = curr_time
  prev_score = curr_score
  prev_coins = curr_coins
  prev_powerup = curr_powerup
  prev_lives = curr_lives
  prev_world = curr_world

  return progress_reward
    + time_penalty
    + score_reward
    + coin_reward
    + powerup_reward
    + completion_reward
    + death_penalty
    + stagnation_penalty
end

function done()
  -- Terminate immediately on death, flagpole grab, or warp.
  return dead_penalized or
    is_dying_or_dead() or
    completion_rewarded or
    is_flag_get() or
    is_warp()
end
