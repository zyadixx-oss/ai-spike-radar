import { fmtInt, fmtNum, fmtPct } from "../api";
import { useTx } from "../i18n";
import { Select, Table, Verdict } from "./ui";

export const M1 = "@M1";

export function ResolutionSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const tx = useTx();
  return (
    <Select label={tx("الدقة", "Resolution")} value={value} onChange={onChange}
      options={[{ value: "tick", label: tx("تيكات (حي)", "Ticks (live)") }, { value: "M1", label: tx("دقيقة — تاريخ طويل", "1-minute — long history") }]} />
  );
}

export function DetectionCheck({ c }: { c: any }) {
  const tx = useTx();
  if (!c) return null;
  if (c.status !== "ok")
    return <div className="text-xs text-muted">{tx("فحص دقة الكشف: لا توجد فترة تداخل كافية مع بيانات التيك بعد", "Detection check: not enough overlap with tick data yet")} ({c.status})</div>;
  const good = c.precision >= 0.9 && c.recall >= 0.8;
  return (
    <Verdict ok={good}>
      <b>{tx("دقة كشف الانفجارات من شموع الدقيقة مقارنة بالتيكات الحقيقية", "Minute-candle spike detection vs real ticks")}</b>{" "}
      ({fmtNum(c.overlap_days, 1)} {tx("يوم تداخل", "days overlap")}): {tx("الدقة", "precision")} {fmtPct(c.precision, 1)} · {tx("الاستدعاء", "recall")} {fmtPct(c.recall, 1)} ·{" "}
      {fmtInt(c.minute_spikes)} / {fmtInt(c.tick_spike_minutes)}
      <div className="mt-1 text-xs opacity-80">
        {tx("الاستدعاء أقل من 100% يعني انفجارات صغيرة تضيع في ضجيج الدقيقة أو انفجارين في نفس الدقيقة؛ النتائج على هذه الدقة تخص الانفجارات المكتشفة فقط.",
            "Recall below 100% = small spikes lost in a minute's noise or two spikes in one minute; results at this resolution concern detected spikes only.")}
      </div>
    </Verdict>
  );
}

export function PowerTable({ rows, unit }: { rows: any[]; unit: string }) {
  const tx = useTx();
  if (!rows?.length) return null;
  return (
    <div>
      <h3 className="mb-1 text-sm font-semibold">{tx("القوة الإحصائية: ماذا تستطيع البيانات الحالية أن تكشف؟", "Statistical power: what can the current data detect?")}</h3>
      <p className="mb-2 text-xs text-muted">
        {tx(`لإشارة تُطلق في 10% من النوافذ غير المتداخلة: أصغر رفع للدقة يمكن كشفه (بثقة 95% وقوة 80%)، وعدد الأيام اللازمة لكشف رفع ×1.5.`,
            "For a signal firing in 10% of non-overlapping windows: smallest precision lift detectable (95% confidence, 80% power), and days of data needed to detect a ×1.5 lift.")}
      </p>
      <Table dense head={[tx("الأفق", "Horizon"), tx("المعدل الطبيعي", "Base rate"), tx(`نوافذ مستقلة (${unit})`, `Independent windows (${unit})`), tx("أصغر رفع قابل للكشف", "Min detectable lift"), tx("أيام لازمة لـ ×1.5", "Days for ×1.5"), tx("متوفر", "Available"), ""]}
        rows={rows.map((p) => [p.horizon, fmtPct(p.base_rate, 2), fmtInt(p.independent_windows),
          p.min_detectable_lift == null || !isFinite(p.min_detectable_lift) ? "—" : `×${fmtNum(p.min_detectable_lift, 2)}`,
          p.days_needed_for_target == null || !isFinite(p.days_needed_for_target) ? "∞" : fmtNum(p.days_needed_for_target, 1),
          fmtNum(p.days_available, 1),
          p.enough_for_target ? <span className="text-emerald-400">✓</span> : <span className="text-amber-300">{tx("غير كافٍ", "not yet")}</span>])} />
    </div>
  );
}
