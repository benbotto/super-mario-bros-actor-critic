local max_x = nil
local last_stomp_max_x = nil
local prev_time = nil
local prev_score = nil
local prev_coins = nil
local prev_powerup = nil
local prev_lives = nil
local prev_world = nil
local prev_level = nil
local dead_penalized = false
local completion_rewarded = false
local stagnant_frames = 0

local function get_x()
  return data.xscrollHi * 256 + data.xscrollLo
end

local function get_powerup_level()
  -- status (0x0756): 0 = small, 1 = tall, >= 2 = fireball
  if data.status > 2 then
    return 2
  end
  return data.status
end

local function is_dying_or_dead()
  -- state (0x000E): 0x06 = dead, 0x0B = dying
  -- vertical_screen_pos (0x00B5): > 1 = falling below screen into a pit
  if data.state == 0x06 or data.state == 0x0B or data.vertical_screen_pos > 1 then
    return true
  end
  if prev_lives ~= nil and data.lives < prev_lives then
    return true
  end
  return false
end

local function is_flag_get()
  -- state (0x000E): 0x04 / 0x05 = flagpole slide & autowalk to castle
  -- event_music (0x00FC): 0x20 = level ending fanfare
  return data.state == 0x04 or data.state == 0x05 or data.event_music == 0x20
end

local function is_castle_complete()
  -- game_mode (0x0770): 2 = End current world (set the moment Mario touches the
  -- axe after Bowser in a castle).
  return data.game_mode == 2
end

local function is_warp()
  if prev_world ~= nil and data.world > prev_world then
    -- level (0x075C) is 0-indexed (3 = x-4 castle).
    if (prev_level or data.level) ~= 3 then
      return true
    end
  end
  return false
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

function reward()
  local curr_x = get_x()
  local curr_score = get_score()
  local curr_powerup = get_powerup_level()

  if max_x == nil then
    max_x = curr_x
    last_stomp_max_x = curr_x - 32
    prev_time = data.time
    prev_score = curr_score
    prev_powerup = curr_powerup
    prev_coins = data.coins
    prev_lives = data.lives
    prev_world = data.world
    prev_level = data.level
    return 0
  end

  -- Coin reward: coin delta * 5 (handles 100-coin wraparound).
  local coin_reward = 0
  local d_coins = data.coins - prev_coins
  if d_coins < -50 then
    d_coins = d_coins + 100
  end
  if d_coins > 0 then
    coin_reward = d_coins / 2
  end

  -- Score reward for killing enemies. Bricks give 50 points, and they're
  -- ignored. Enemies give 100, 200, 300, ...
  -- Gated on advancing > 32px (2 tiles) past the last stomp to prevent shell
  -- farming between pipes/on stairs.
  local d_score = curr_score - prev_score
  local gained_powerup = curr_powerup > prev_powerup
  local stomped_enemy = d_score >= 100 and d_coins == 0 and not gained_powerup
  local score_reward = 0
  if stomped_enemy and curr_x >= last_stomp_max_x + 32 then
    score_reward = 15.0
    last_stomp_max_x = curr_x
  end

  -- Horizontal progress reward.
  -- When swimming forward progress is rewarded.
  -- Otherwise, when Mario jumps, this reward is escrowed until he lands on the
  -- ground or on an enemy.
  -- Over 300 ignored for pipe warps.
  -- Max distance is about 242px, hence the scaling.
  -- No reward when x velocity is 0 (standing still on a left-right lift).
  local progress_reward = 0
  local dx = curr_x - max_x
  local is_grounded = data.vertical_screen_pos == 1 and data.float == 0
  if dx > 0 then
    if data.swimming == 1 then
      progress_reward = dx / 4.0
      max_x = curr_x
    elseif (is_grounded or stomped_enemy) and data.x_vel > 0 then
      if dx < 300 then
        progress_reward = dx / 4.0
      end
      max_x = curr_x
    end
  end

  -- Number of frames with no forward progress and no coins, like if Mario's
  -- stuck next to a pipe. This causes early termination because the
  -- RolloutBuffer gets filled with repetitive garbage otherwise.
  if progress_reward > 0 or coin_reward > 0 then
    stagnant_frames = 0
  else
    stagnant_frames = stagnant_frames + 1
  end

  -- Pause stagnation timer and sync x-frontiers during non-gameplay states
  -- (0x08 is normal, 0x00 = black screen area load, 0x02/0x03/0x07 = pipe
  -- entry/exit, etc.).
  local in_transition = data.state ~= 0x08 and not is_dying_or_dead()
  if in_transition then
    stagnant_frames = 0
    -- This happens when Mario goes through an L pipe at the end of an
    -- underground level. x decreases.
    if curr_x < max_x - 32 then
      max_x = curr_x
      last_stomp_max_x = curr_x - 32
    end
  end

  -- Time penalty every frame.
  local time_penalty = -0.1

  -- Completion (+50) and Death (-25).
  local completion_reward = 0
  if not completion_rewarded and (is_flag_get() or is_castle_complete()) then
    completion_reward = 50
    completion_rewarded = true
  end

  -- Death penalty if Mario dies, or spends about 5 seconds (300 frames) in the
  -- same spot.
  local death_penalty = 0
  if not dead_penalized and (is_dying_or_dead() or stagnant_frames >= 300) then
    death_penalty = -25
    dead_penalized = true
  end

  prev_time = data.time
  prev_score = curr_score
  prev_powerup = curr_powerup
  prev_coins = data.coins
  prev_lives = data.lives
  prev_world = data.world
  prev_level = data.level

  return progress_reward +
    coin_reward +
    score_reward +
    time_penalty +
    completion_reward +
    death_penalty
end

function done()
  return dead_penalized or
    is_dying_or_dead() or
    completion_rewarded or
    is_flag_get() or
    is_castle_complete() or
    is_warp()
end
