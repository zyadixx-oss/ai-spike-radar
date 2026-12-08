import { fmtCI, fmtNum, fmtPct, fmtTime, useApi } from "../api";
import { Card, Empty, Json, Loader, Pill, Table, Verdict } from "../components/ui";
import { useI18n, useTx } from "../i18n";

const AR: Record<string, string> = {
  "no reliable evidence yet": "لا يوجد دليل موثوق بعد",
  "not yet tested": "لم يُختبر بعد",
  "no timeframe produced a validated rule": "لم ينتج أي فريم قاعدة اجتازت التحقق",
  "no robust (FDR + replicated) pre-spike pattern found": "لم يُعثر على نمط قوي قبل الانفجار (FDR + تكرار)",
  "no strategy survived validation FDR": "لم تنجُ أي استراتيجية من تصحيح FDR على التحقق",
  "no model with a validated alert threshold yet": "لا يوجد بعد نموذج بحد إنذار مُتحقق منه",
};

export function useLocalized() {
  const { lang } = useI18n();
  return (v: string) => {
    if (lang !== "ar" || !v) return v;
    if (v.startsWith("yes — approved on holdout for ")) return "نعم — اعتُمد على الاختبار النهائي للآفاق: " + v.slice(30);
    return AR[v] ?? v;
  };
}

function Ans({ v, render }: { v: any; render: (x: any[]) => any }) {
  const loc = useLocalized();
  if (Array.isArray(v)) return v.length ? render(v) : <span className="text-muted">—</span>;
  if (v == null) return <span className="text-muted">—</span>;
  return <span className="text-muted">{loc(String(v))}</span>;
}

export default function Reports() {
  const { t } = useI18n();
  const tx = useTx();
  const { data, error, loading } = useApi<any>("/reports/summary", 60000);
  const download = () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `spike-radar-report-${Date.now()}.json`;
    a.click();
  };
  return (
    <div className="space-y-4">
      <Card title={t("nav_reports")} right={data && <button className="text-xs text-accent" onClick={download}>⬇ JSON</button>}>
        <p className="text-xs text-muted">{data?.disclaimer} · {fmtTime(data?.generated_at)}</p>
        <Loader error={error} loading={loading && !data} />
        {data && !data.symbols?.length && <Empty />}
      </Card>
      {data?.symbols?.map((s: any) => (
        <Card key={s.symbol} title={s.display_name} right={<span className="text-xs text-muted">{fmtNum(s.data?.days, 1)} d · {s.spikes ?? 0} {t("spikes")}</span>}>
          <div className="space-y-3 text-sm">
            <Verdict ok={s.q1_better_than_chance?.approved_horizons?.length > 0}>
              <b>{tx("1) هل يمكن التوقع أفضل من الصدفة؟", "1) Predictable better than chance?")}</b> <Loc v={s.q1_better_than_chance?.answer} />
              {s.q1_better_than_chance?.best_test && (
                <span className="ms-2 font-mono text-xs">best test BSS {fmtNum(s.q1_better_than_chance.best_test.bss, 4)} {fmtCI(s.q1_better_than_chance.best_test.ci95?.[0], s.q1_better_than_chance.best_test.ci95?.[1])} ({s.q1_better_than_chance.best_test.horizon}, {s.q1_better_than_chance.best_test.model}{s.q1_better_than_chance.best_test.approved ? "" : `, ${t("not_approved")}`})</span>
              )}
            </Verdict>
            <div><b>{tx("هل الانفجارات عديمة الذاكرة؟", "Are spikes memoryless?")}</b>{" "}
              {s.q_memoryless == null ? "—" : s.q_memoryless ? <Pill tone="#22c55e">{t("yes")}</Pill> : <Pill tone="#f59e0b">{t("no")}</Pill>}
              <span className="ms-2 font-mono text-xs text-muted">Weibull k={fmtNum(s.interarrival?.weibull_shape, 3)} · geometric fit p={fmtNum(s.interarrival?.gof_vs_geometric?.p_value, 3)} · hazard χ² p={fmtNum(s.interarrival?.hazard_flatness_chi2?.p_value, 3)}</span>
            </div>
            <div><b>{tx("2) أفضل فريم", "2) Best timeframe")}:</b>{" "}
              <Ans v={s.q2_best_timeframe} render={(x) => x.map((r: any, i: number) => <Pill key={i} tone={r.test_confirmed ? "#22c55e" : "#eab308"}>{r.horizon}: {r.timeframe} (val ×{fmtNum(r.best_val_lift, 2)}, test ×{fmtNum(r.test_lift, 2)})</Pill>)} />
            </div>
            <div><b>{tx("3) الأنماط التي تسبق الانفجارات", "3) Patterns that precede spikes")}:</b>{" "}
              <Ans v={s.q3_patterns} render={(x) => <Table dense head={["Window", "Stat", "AUC", "q"]} rows={x.map((p: any) => [p.window, p.stat, fmtNum(p.auc, 3), fmtNum(p.q_value, 4)])} />} />
            </div>
            <div><b>{tx("4) أفضل استراتيجية", "4) Best strategy")}:</b>{" "}
              <Ans v={s.q4_best_strategy} render={(x) => <Table dense head={[t("horizon"), "Family", "TF", "Rule", "Val lift", "Test lift", ""]}
                rows={x.map((r: any) => [r.horizon, r.family, r.timeframe, `${r.feature} ${r.side} ${r.q ?? ""}`, fmtNum(r.val_lift, 2), fmtNum(r.test_lift, 2), r.test_confirmed ? "✓" : "—"])} />} />
            </div>
            <div><b>{tx("5) مدة الإنذار المبكر", "5) Early-warning lead time")}:</b>{" "}
              <Ans v={Array.isArray(s.q5_lead_time) ? s.q5_lead_time.filter((r: any) => r.mean_warning_lead_sec != null) : s.q5_lead_time} render={(x) => x.map((r: any, i: number) => <Pill key={i}>{r.horizon}: {fmtNum(r.mean_warning_lead_sec, 1)}s · {tx("مكتشف", "detected")} {fmtPct(r.spikes_detected_share, 0)}</Pill>)} />
            </div>
            <div><b>{tx("6) نسبة الإنذارات الكاذبة", "6) False-alarm rate")}:</b>{" "}
              <Ans v={(s.q6_false_alarms?.holdout || []).filter((r: any) => r.false_discovery_rate != null)} render={(x) => x.map((r: any, i: number) => <Pill key={i} tone="#f97316">{r.horizon}: FDR {fmtPct(r.false_discovery_rate, 1)} · FAR {fmtPct(r.false_alarm_rate, 1)}</Pill>)} />
            </div>
            <div><b>{tx("7) هل تستمر النتائج على البيانات الجديدة؟", "7) Do results hold on new data?")}</b>{" "}
              <Ans v={s.q7_forward} render={(x) => x.map((r: any, i: number) => <Pill key={i} tone={r.bss_vs_base_rate > 0 ? "#22c55e" : "#8b95a7"}>{r.horizon}: n={r.n} BSS {fmtNum(r.bss_vs_base_rate, 4)}</Pill>)} />
            </div>
            <LongHistory h={s.long_history} power={s.power} />
            <details className="text-xs"><summary className="cursor-pointer text-muted">JSON</summary><Json data={s} /></details>
          </div>
        </Card>
      ))}
    </div>
  );
}

function LongHistory({ h, power }: { h: any; power: any[] }) {
  const tx = useTx();
  const best = (rows: any[]) => (rows || []).filter((p) => typeof p.min_detectable_lift === "number" && isFinite(p.min_detectable_lift))
    .sort((a, b) => a.min_detectable_lift - b.min_detectable_lift)[0];
  const pt = best(power);
  return (
    <div className="rounded-lg border border-line bg-panel2 p-3 text-sm">
      <b>{tx("التاريخ الطويل (شموع الدقيقة من Deriv)", "Long history (Deriv 1-minute candles)")}</b>
      {!h ? (
        <div className="mt-1 text-xs text-muted">{tx("لم يكتمل تحليل التاريخ الطويل بعد (يعمل كل 12 ساعة بعد جلب الشموع).", "Long-history analysis has not run yet (runs every 12h after candles are fetched).")}</div>
      ) : (
        <div className="mt-1 space-y-1 text-xs">
          <div>{tx("التغطية", "Coverage")}: {fmtNum(h.days, 0)} {tx("يوم", "days")} · {h.spikes ?? "—"} {tx("انفجار مكتشف", "detected spikes")}</div>
          <div>{tx("عديم الذاكرة؟", "Memoryless?")} {h.memoryless == null ? "—" : h.memoryless ? <Pill tone="#22c55e">{tx("نعم", "yes")}</Pill> : <Pill tone="#f59e0b">{tx("لا", "no")}</Pill>}
            {" "}· {tx("أنماط قوية", "robust patterns")}: {h.robust_patterns ?? "—"}
            {" "}· {tx("آفاق معتمدة", "approved horizons")}: {h.approved_horizons?.length ? h.approved_horizons.join(", ") : `0 / ${h.trained_horizons ?? 0}`}
            {" "}· {tx("قواعد مؤكدة", "confirmed rules")}: {Object.values<any>(h.arena_confirmed || {}).reduce((a: number, b: any) => a + (b || 0), 0)}</div>
          {h.detection_check?.status === "ok" && <div>{tx("دقة الكشف مقابل التيكات", "Detection vs ticks")}: {tx("دقة", "precision")} {fmtPct(h.detection_check.precision, 0)} · {tx("استدعاء", "recall")} {fmtPct(h.detection_check.recall, 0)}</div>}
          {best(h.power) && <div>{tx("أصغر رفع قابل للكشف بالتاريخ الطويل", "Smallest detectable lift with long history")}: ×{fmtNum(best(h.power).min_detectable_lift, 2)} ({best(h.power).horizon})</div>}
        </div>
      )}
      {pt && <div className="mt-1 text-xs text-muted">{tx("ببيانات التيك وحدها: أصغر رفع قابل للكشف", "With tick data alone: smallest detectable lift")} ×{fmtNum(pt.min_detectable_lift, 2)} ({pt.horizon})</div>}
    </div>
  );
}

function Loc({ v }: { v: string }) {
  const loc = useLocalized();
  return <>{loc(v)}</>;
}
