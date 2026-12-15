-- One atomic operation for a transaction. KEYS: replay guard, last-seen hash,
-- then (history, counters, maxima) for each non-null entity in ARGV[4].
-- ARGV: second, amount, TTL, entity kinds, ascending window widths.
local now, amount = tonumber(ARGV[1]), tonumber(ARGV[2])
local ttl, kinds = ARGV[3], ARGV[4]
local width = tonumber(ARGV[#ARGV])
local upper = '(' .. ARGV[1]
local cutoff = '(' .. string.format('%.0f', now - width)
local call = redis.call
local function decimal(n)
    -- Redis integer replies and Lua's default tostring lose fractional precision.
    return string.format('%.17g', n)
end

-- Validate all three keys before touching any history. A Lua error does not
-- automatically undo writes that preceded it.
if call('EXISTS', KEYS[1]) == 1 then
    return redis.error_reply('DUPLICATE_TRANSACTION')
end
local entities = {}
for i = 1, #kinds do
    local k = 3 * i
    local z, state, peaks = KEYS[k], KEYS[k+1], KEYS[k+2]
    local last = tonumber(call('HGET', KEYS[2], z))
    if last and now < last then
        return redis.error_reply('OUT_OF_ORDER')
    end
    local s = call('HMGET', state, 'n', 'total', 'before_n', 'before_total', 'peak', 'prev')
    local product = string.sub(kinds, i, i) == 'P'
    if last and (product and not s[1] or
            (now - last <= width and (not s[1] or call('EXISTS', z) == 0))) then
        return redis.error_reply('HISTORY_EXPIRED')
    end
    entities[i] = {z=z, state=state, peaks=peaks, last=last, product=product, s=s}
end

-- The queue contains completed seconds, ordered by time with strictly decreasing
-- peaks. A newer peak dominates any smaller, older one in every future window.
local function push_peak(key, timestamp, peak)
    while true do
        local tail = call('ZREVRANGE', key, 0, 0)[1]
        if not tail or tonumber(tail) > peak then break end
        call('ZREM', key, tail)
    end
    call('ZADD', key, timestamp, decimal(peak))
end

local output = {}
for i, e in ipairs(entities) do
    local s = e.s
    local n, total = tonumber(s[1]) or 0, tonumber(s[2]) or 0
    local before_n, before_total, prev, peak = n, total, e.last, amount
    call('ZREMRANGEBYSCORE', e.z, '-inf', cutoff)
    if e.last == now then
        -- Every transaction in this second sees the same previous second.
        before_n, before_total = tonumber(s[3]), tonumber(s[4])
        prev = tonumber(s[6])
        peak = math.max(tonumber(s[5]), amount)
    elseif not e.product then
        call('ZREMRANGEBYSCORE', e.peaks, '-inf', cutoff)
        if e.last and now - e.last <= width then
            push_peak(e.peaks, e.last, tonumber(s[5]))
        else
            n, total, before_n, before_total = 0, 0, 0, 0
        end
    end

    local row = {prev and now - prev or false, before_n, decimal(before_total)}
    for w = 5, #ARGV do
        local lower = now - tonumber(ARGV[w])
        -- The first member in [lower, now) stores the prefix immediately before
        -- that transaction. Prefix subtraction counts every tie at the left edge.
        local first = call('ZRANGEBYSCORE', e.z, lower, upper, 'LIMIT', 0, 1)[1]
        local count, sum, maximum = 0, 0, false
        if first then
            local pos = string.find(first, ':', 1, true)
            count = before_n - tonumber(string.sub(first, 1, pos-1))
            sum = before_total - tonumber(string.sub(first, pos+1))
            if not e.product then
                maximum = call('ZRANGEBYSCORE', e.peaks, lower, upper, 'LIMIT', 0, 1)[1]
            end
        end
        row[#row+1] = {count, decimal(sum), maximum}
    end
    output[i] = row

    -- A fixed-width sequence orders distinct members with identical scores.
    local member = string.format('%016.0f', n) .. ':' .. decimal(total)
    call('ZADD', e.z, ARGV[1], member)
    call('HSET', e.state, 'n', n+1, 'total', decimal(total+amount),
        'before_n', before_n, 'before_total', decimal(before_total),
        'peak', decimal(peak), 'prev', prev or '')
    call('HSET', KEYS[2], e.z, ARGV[1])
    call('EXPIRE', e.z, ttl)
    if not e.product then
        call('EXPIRE', e.state, ttl)
        call('EXPIRE', e.peaks, ttl)
    end
end
call('SET', KEYS[1], '1', 'EX', ttl)
return output
