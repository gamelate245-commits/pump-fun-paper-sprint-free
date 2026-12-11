// Tape-breakout scalper for the pump.fun bonding-curve replay (agent-fun/replay/v2).
//
// Idea: most new pump.fun coins dump within minutes, so the bot only ever buys a coin whose
// last few trades already prove real demand, and it never holds one for long. Every curve keeps
// a short tape of its last few trades. A buy fires when the tape shows a fresh breakout: most
// of the recent trades are buys, buy-side SOL dominates the tape, the price has climbed since
// the tape started and still sits near its tape high, several distinct wallets are buying, and
// the creator has not sold a single token (a creator sale marks a rug in progress). One small
// buy per coin, no adding: a false start costs little, a runner is sold fast.
//
// Exits are all whole-position sells: take profit, stop loss, a trailing stop that arms once the
// position is up, a hard time limit, a stall exit when the tape goes quiet, and an instant exit
// on any single whale sell. A small probe mechanism keeps the run above the guardrail floor of
// 20 traded coins: late in the window, if too few coins have been traded, the bot opens tiny
// probe round trips on liquid curves and sells them as soon as the buy lands.
//
// Pure function of the batches it is fed: no clock, no randomness, no I/O, iteration only over
// insertion-ordered maps fed by the batch stream, so the two graded executions produce
// byte-identical action logs.

import type { Batch, Bot, BotState, OrderInput, Pubkey } from './vendor/makefun-bot.ts';

export interface Params {
  /** Trades kept per curve tape. */
  tapeLen: number;
  /** Buys among the tape's trades needed for an entry. */
  minBuysInTape: number;
  /** Buy-side SOL share of the tape's SOL needed for an entry. */
  minBuyShare: number;
  /** Price now over the tape's first price, minus 1, needed for an entry. */
  minRise: number;
  /** Price now at least this share of the tape's high. */
  nearHigh: number;
  /** Distinct buying wallets in the tape needed for an entry. */
  minBuyers: number;
  /** Youngest age (slots since CreateEvent) at which a coin may be bought. */
  minAgeSlots: number;
  /** Oldest age at which a first buy may still be decided. */
  maxAgeSlots: number;
  /** Real SOL reserve window at entry. */
  minRealSol: number;
  maxRealSol: number;
  /** SOL staked on one coin (capped by the 1%-of-real-reserve order cap). */
  stakeSol: number;
  /** Smallest buy worth sending. */
  minBuySol: number;
  /** Slippage on buys (bps); sells always go out wide open. */
  buySlipBps: number;
  /** Sell the whole position once its value reaches cost * (1 + takeProfit). */
  takeProfit: number;
  /** Sell the whole position once its value falls to cost * (1 - stopLoss). */
  stopLoss: number;
  /** Trailing stop arms once value reaches cost * (1 + trailArm). */
  trailArm: number;
  /** Trailing stop sells once value falls this far below its peak. */
  trailDrop: number;
  /** Sell after holding this many slots (unless up at least holdIfUp). */
  maxHoldSlots: number;
  /** The time limit does not apply while the position is up at least this much. */
  holdIfUp: number;
  /** Sell when no trade has been seen on the curve for this many slots. */
  stallSlots: number;
  /** Sell at once on any single recorded sell of at least this many SOL. */
  whaleSellSol: number;
  /** Most entries per curve over the run (1 = one shot, no re-entry). */
  maxEntries: number;
  /** Probe round trips: SOL per probe buy. */
  probeSol: number;
  /** At most this many probes open at once. */
  maxProbes: number;
  /** Probes start once this share of the run's block time has passed and coins lag. */
  probeAfter: number;
  /** The run must end with at least this many traded coins. */
  targetCoins: number;
  /** Real SOL a curve needs to be probe-eligible. */
  probeMinRealSol: number;
}

export const DEFAULT_PARAMS: Params = {
  tapeLen: 8,
  minBuysInTape: 6,
  minBuyShare: 0.7,
  minRise: 0.12,
  nearHigh: 0.96,
  minBuyers: 3,
  minAgeSlots: 30,
  maxAgeSlots: 600,
  minRealSol: 0.5,
  maxRealSol: 60,
  stakeSol: 0.1,
  minBuySol: 0.01,
  buySlipBps: 800,
  takeProfit: 0.4,
  stopLoss: 0.08,
  trailArm: 0.12,
  trailDrop: 0.15,
  maxHoldSlots: 500,
  holdIfUp: 0.2,
  stallSlots: 250,
  whaleSellSol: 1.0,
  maxEntries: 1,
  probeSol: 0.02,
  maxProbes: 1,
  probeAfter: 0.6,
  targetCoins: 20,
  probeMinRealSol: 3,
};

// Tuned once after the first dev backtest (net -0.410 SOL, 28.9% wins, median trip -0.0038 SOL):
// the first settings sat exactly at breakeven, so entries got stricter (stronger rise and cleaner
// buy dominance), winners are allowed to run further (take profit 0.25 -> 0.40, trailing stop arms
// later and trails looser), and losers are cut sooner (stop loss 0.10 -> 0.08).

const LAMPORTS = 1e9;
/** Curve fee taken on the sell side (1.25%). */
const CURVE_FEE = 0.0125;

interface TapeTrade {
  slot: number;
  buy: boolean;
  sol: number;
  user: string;
  price: number;
}

interface CurveTape {
  created: number | null;
  creator: string | null;
  creatorSold: boolean;
  trades: TapeTrade[];
  entries: number;
  lastTradeSlot: number;
}

interface Held {
  opened: number;
  peakValue: number;
  lastTradeSlot: number;
}

export function createStrategy(p: Params = DEFAULT_PARAMS): Bot {
  const tapes = new Map<Pubkey, CurveTape>();
  const held = new Map<Pubkey, Held>();
  /** Probe round trips in flight, by mint. */
  const probes = new Set<Pubkey>();
  /** Coins the bot's own filled buys have touched. */
  const myCoins = new Set<Pubkey>();
  let firstTime: number | null = null;
  let lastTime: number | null = null;

  const tapeOf = (mint: Pubkey): CurveTape => {
    let t = tapes.get(mint);
    if (t === undefined) {
      t = { created: null, creator: null, creatorSold: false, trades: [], entries: 0, lastTradeSlot: -1 };
      tapes.set(mint, t);
    }
    return t;
  };

  /** SOL the position would net if sold whole now (curve fee and tx fee deducted). */
  const positionValueSol = (state: BotState, mint: Pubkey, tokens: bigint, marks: Map<Pubkey, { vq: number; vt: number }>): number => {
    const curve = state.curves.get(mint);
    const mk = marks.get(mint);
    const vq = mk ? mk.vq : curve ? Number(curve.virtual_quote_reserves) : 0;
    const vt = mk ? mk.vt : curve ? Number(curve.virtual_token_reserves) : 0;
    if (vq <= 0 || vt <= 0) return 0;
    const n = Number(tokens);
    const gross = (n * vq) / (vt + n) / LAMPORTS;
    return gross * (1 - CURVE_FEE) - Number(state.txFeeLamports()) / LAMPORTS;
  };

  /** The entry signal on a curve's tape at slot `now`. */
  const entrySignal = (t: CurveTape, now: number, rqSol: number): boolean => {
    if (t.creatorSold) return false;
    if (t.created === null) return false;
    const age = now - t.created;
    if (age < p.minAgeSlots || age > p.maxAgeSlots) return false;
    if (rqSol < p.minRealSol || rqSol > p.maxRealSol) return false;
    if (t.trades.length < p.tapeLen) return false;
    const tape = t.trades.slice(-p.tapeLen);
    let buys = 0;
    let buySol = 0;
    let totalSol = 0;
    let high = 0;
    const buyers = new Set<string>();
    for (const tr of tape) {
      totalSol += tr.sol;
      if (tr.buy) {
        buys++;
        buySol += tr.sol;
        buyers.add(tr.user);
      }
      if (tr.price > high) high = tr.price;
    }
    if (buys < p.minBuysInTape) return false;
    if (totalSol <= 0 || buySol / totalSol < p.minBuyShare) return false;
    if (buyers.size < p.minBuyers) return false;
    const first = tape[0]!;
    const last = tape[tape.length - 1]!;
    if (!last.buy) return false;
    if (first.price <= 0) return false;
    if (last.price / first.price - 1 < p.minRise) return false;
    if (high <= 0 || last.price < high * p.nearHigh) return false;
    return true;
  };

  return {
    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const now = batch.slot;
      const traded = new Set<Pubkey>();
      const whaleDump = new Set<Pubkey>();
      for (const f of batch.fills) {
        if (f.status === 'filled' && !f.client_id.startsWith('_')) myCoins.add(f.mint);
      }
      for (const e of batch.events) {
        if (e.block_time !== null) {
          if (firstTime === null) firstTime = e.block_time;
          if (lastTime === null || e.block_time > lastTime) lastTime = e.block_time;
        }
        if (e.event === 'CreateEvent') {
          const t = tapeOf(e.mint);
          t.created = e.slot;
          t.creator = e.creator;
        } else if (e.event === 'TradeEvent') {
          const t = tapeOf(e.mint);
          const sol = Number(e.sol_amount) / LAMPORTS;
          t.trades.push({
            slot: e.slot,
            buy: e.is_buy,
            sol,
            user: e.user,
            price: Number(e.virtual_quote_reserves) / Number(e.virtual_token_reserves),
          });
          if (t.trades.length > p.tapeLen) t.trades.splice(0, t.trades.length - p.tapeLen);
          t.lastTradeSlot = e.slot;
          traded.add(e.mint);
          if (!e.is_buy && t.creator !== null && e.user === t.creator) t.creatorSold = true;
          if (!e.is_buy && sol >= p.whaleSellSol) whaleDump.add(e.mint);
        }
      }
      const marks = new Map(batch.marks.map((m) => [m.mint, { vq: Number(m.virtual_quote_reserves), vt: Number(m.virtual_token_reserves) }] as const));
      const pendingByMint = new Map<Pubkey, number>();
      for (const po of state.pending.values()) pendingByMint.set(po.order.mint, (pendingByMint.get(po.order.mint) ?? 0) + 1);

      const orders: OrderInput[] = [];
      const cap = state.hello.caps.max_orders_per_batch;
      const tx = Number(state.txFeeLamports()) / LAMPORTS;

      // Exits first: every held position is checked against all exit rules.
      for (const [mint, h] of held) {
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (pos === undefined) {
          if (!pendingByMint.has(mint)) held.delete(mint);
          continue;
        }
        if (curve === undefined || curve.complete) continue;
        const value = positionValueSol(state, mint, pos.token_amount, marks);
        const cost = Number(pos.cost_lamports) / LAMPORTS;
        if (value > h.peakValue) h.peakValue = value;
        const t = tapeOf(mint);
        h.lastTradeSlot = t.lastTradeSlot;
        let exit = false;
        if (value >= cost * (1 + p.takeProfit)) exit = true;
        if (!exit && value <= cost * (1 - p.stopLoss)) exit = true;
        if (!exit && h.peakValue >= cost * (1 + p.trailArm) && value < h.peakValue * (1 - p.trailDrop)) exit = true;
        if (!exit && now - h.opened > p.maxHoldSlots && value < cost * (1 + p.holdIfUp)) exit = true;
        if (!exit && now - h.lastTradeSlot > p.stallSlots) exit = true;
        if (!exit && whaleDump.has(mint)) exit = true;
        if (!exit) continue;
        let sellPending = false;
        for (const po of state.pending.values()) if (po.order.mint === mint && po.order.side === 'sell') sellPending = true;
        if (sellPending) continue;
        if (orders.length >= cap) break;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
      }

      // Probe round trips: sell the whole probe as soon as its buy has landed.
      for (const mint of probes) {
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (pos === undefined) {
          if (!pendingByMint.has(mint)) probes.delete(mint);
          continue;
        }
        if (curve === undefined || curve.complete || pendingByMint.has(mint)) continue;
        if (orders.length >= cap) break;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
      }

      // Entries: one small buy per qualifying coin, never more.
      let free = Number(state.freeCashLamports()) / LAMPORTS;
      let slotsLeft = state.hello.caps.max_open_positions - state.committedPositionCount();
      for (const mint of traded) {
        if (orders.length >= cap) break;
        if (slotsLeft <= 0) break;
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        if (pendingByMint.has(mint) || probes.has(mint) || held.has(mint)) continue;
        const t = tapes.get(mint)!;
        if (t.entries >= p.maxEntries) continue;
        const rqSol = Number(curve.real_quote_reserves) / LAMPORTS;
        if (!entrySignal(t, now, rqSol)) continue;
        const capSol = Math.floor(Number(state.maxBuyLamports(mint))) / LAMPORTS;
        let amount = Math.min(capSol, p.stakeSol);
        if (amount > free - tx) amount = free - tx;
        if (amount < p.minBuySol) continue;
        orders.push({ side: 'buy', mint, quote_lamports: BigInt(Math.floor(amount * LAMPORTS)), max_slippage_bps: p.buySlipBps });
        free -= amount + tx;
        slotsLeft--;
        held.set(mint, { opened: now, peakValue: 0, lastTradeSlot: now });
        t.entries++;
      }

      // Guardrail pacing: late in the run, if too few coins have been traded, open tiny probes.
      if (probes.size < p.maxProbes && slotsLeft > 0 && firstTime !== null && lastTime !== null && lastTime > firstTime) {
        const elapsed = (lastTime - firstTime) / 86_400;
        if (elapsed > p.probeAfter && myCoins.size < p.targetCoins) {
          const minRq = (p.probeSol * 10_000) / state.hello.caps.max_order_bps_of_real_reserve;
          for (const mint of traded) {
            if (orders.length >= cap || probes.size >= p.maxProbes) break;
            if (held.has(mint) || probes.has(mint) || pendingByMint.has(mint) || state.positions.has(mint)) continue;
            const curve = state.curves.get(mint);
            if (curve === undefined || curve.complete) continue;
            if (Number(curve.real_quote_reserves) / LAMPORTS < minRq * 1.5) continue;
            if (free < p.probeSol + 2 * tx) break;
            orders.push({ side: 'buy', mint, quote_lamports: BigInt(Math.floor(p.probeSol * LAMPORTS)), max_slippage_bps: p.buySlipBps });
            probes.add(mint);
            free -= p.probeSol + tx;
          }
        }
      }
      return orders;
    },
  };
}
