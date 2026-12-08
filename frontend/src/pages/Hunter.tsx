import { useEffect, useState } from "react";
import { api, fmtCI, fmtInt, fmtNum, fmtPct, fmtTime, ltr, useApi } from "../api";
import { Btn, Card, Empty, Loader, Pill, Select, Table, Verdict } from "../components/ui";
import { useI18n, useTx } from "../i18n";

/** Arabic for the lab's verdict sentences (matched by their stable English prefix). */
const AR: [string, string][] = [
  ["quota-like", "يشبه الحصة: تذبذب عدد الانفجارات أقل من الصدفة — الانفجارات تبدو مقننة، والانفجار المتأخر أرجح فعلًا"],
  ["clustered", "متكتل: الانفجارات تأتي في دفعات أكثر من الصدفة"],
  ["consistent with independent spikes", "متسق مع انفجارات مستقلة — لا توجد حصة"],
  ["no index announces", "لا يوجد مؤشر يسبق انفجارات مؤشر آخر (كل الروابط ضمن الصدفة)"],
  ["spike rate is constant", "معدل الانفجارات ثابت عبر الزمن (لا أنظمة، لا أثر لساعة اليوم، لا استمرارية)"],
  ["rate is NOT constant", "المعدل ليس ثابتًا: "],
  ["no hunting strategy", "لا توجد استراتيجية صيد ذات قيمة متوقعة موجبة خارج العينة بعد التكاليف"],
  ["positive expected value", "قيمة متوقعة موجبة خارج العينة بعد التكاليف: "],
  ["ticks between spikes behave", "التيكات بين الانفجارات تتصرف كضجيج مستقل — لا بنية قابلة للاستغلال"],
  ["volatility clustering only", "تكتل في حجم الحركة فقط، لا في اتجاهها — غير مفيد لتوقيت الانفجار"],
  ["directional structure", "بنية اتجاهية بين الانفجارات: "],
];

function useVerdict() {
  const { lang } = useI18n();
  return (v?: string) => {
    if (!v) return "—";
    if (lang !== "ar") return v;
    for (const [en, ar] of AR) if (v.startsWith(en)) return ar.endsWith(": ") ? ar + v.split(": ").slice(1).join(": ") : ar;
    if (/^\d+ lead-lag link/.test(v)) return `${v.split(" ")[0]} رابط تقدّم/تأخر نجا من FDR — انفجار مؤشر يرفع احتمال انفجار مؤشر آخر`;
    return v;
  };
}

const good = (v?: string) => !!v && /^(quota-like|clustered|positive expected|directional structure|rate is NOT|\d+ lead-lag)/.test(v);

function VPill({ v }: { v?: string }) {
  const tr = useVerdict();
  if (!v) return <span className="text-muted">—</span>;
  const tone = good(v) ? "#22c55e" : "#8b95a7";
  return <span className="whitespace-normal text-xs" style={{ color: tone }}>{good(v) ? "◆ " : ""}{tr(v)}</span>;
}

export default function Hunter() {
  const { t } = useI18n();
  const tx = useTx();
  const { data, error, loading } = useApi<any>("/hunter", 60000);
  const h = data?.hunter;
  const syms = Object.entries<any>(h?.symbols || {});
  const [sel, setSel] = useState("");
  const [llRes, setLlRes] = useState("ticks");
  useEffect(() => { if (!sel && syms.length) setSel(syms[0][0]); }, [syms.length, sel]);
  const s = h?.symbols?.[sel];
  const ll = llRes === "ticks" ? h?.lead_lag_ticks : h?.lead_lag_m1;
  const findings = syms.flatMap(([, v]) => [v.ticks?.dispersion?.verdict, v.m1?.dispersion?.verdict, v.ticks?.economics?.verdict,
    v.m1?.regimes?.verdict, v.ticks?.randomness?.verdict]).concat([h?.lead_lag_ticks?.verdict, h?.lead_lag_m1?.verdict]).filter(good);

  return (
    <div className="space-y-4">
      <Card title={tx("مختبر صيد الانفجارات", "Spike Hunter Lab")} right={
        <div className="flex items-center gap-2">
          {h && <span className="text-xs text-muted">{fmtTime(h.created_at)}{h.multiple_testing ? <> · {fmtInt(h.multiple_testing.hypotheses)} {tx("فرضية، تصحيح FDR على كامل التشغيل", "hypotheses, FDR-corrected across the whole run")}</> : null}</span>}
          <Btn onClick={() => api("/jobs/hunter", { method: "POST" })}>{t("run_now")}</Btn>
        </div>}>
        <p className="text-xs leading-relaxed text-muted">
          {tx("يبحث عن ثغرات في طريقة توليد الانفجارات نفسها: حصة ثابتة، تقدّم مؤشر على آخر، تغيّر المعدل مع الزمن، القيمة المتوقعة للصيد بعد التكاليف، وبنية في التيكات. كل اختبار له فرضية عدم وقيمة p صحيحة وتصحيح للاختبارات المتعددة، ومُختبَر على بيانات عشوائية (يجب ألا يجد شيئًا) وعلى ثغرة مزروعة (يجب أن يكتشفها).",
              "Looks for weaknesses in how spikes are generated: a quota, one index leading another, a drifting rate, the expected value of hunting after costs, and structure in the ticks. Every test has a null hypothesis, a valid p-value and multiple-testing control, and is checked on random data (must find nothing) and on a planted weakness (must find it).")}
        </p>
        <Loader error={error} loading={loading && !data} />
        {data && !h && <Empty>{tx("لم يعمل المختبر بعد — اضغط \"تشغيل الآن\" (يحتاج بيانات تيك وشموع دقيقة).", "The lab has not run yet — press Run now (needs tick data and 1-minute candles).")}</Empty>}
        {h && (
          <div className="mt-3">
            <Verdict ok={findings.length > 0}>
              {findings.length
                ? tx(`ظهرت ${findings.length} نتيجة تستحق المتابعة — يجب تأكيدها على بيانات جديدة قبل الاعتماد عليها.`, `${findings.length} finding(s) worth following up — they must be confirmed on new data before relying on them.`)
                : tx("لم يُعثر على أي ثغرة: الانفجارات تتصرف كأحداث مستقلة بمعدل ثابت، ولا توجد استراتيجية صيد رابحة بعد التكاليف.", "No weakness found: spikes behave like independent events at a constant rate, and no hunting strategy is profitable after costs.")}
            </Verdict>
          </div>
        )}
      </Card>

      {h && (
        <Card title={tx("الخلاصة لكل مؤشر", "Summary per index")}>
          <Table dense
            head={[t("symbol"), tx("الاحتفاظ الدائم %/يوم (تيك)", "Always-hold %/day (ticks)"), tx("الاحتفاظ الدائم %/يوم (تاريخ طويل)", "Always-hold %/day (long history)"),
              tx("اختبار الحصة", "Quota test"), tx("اقتصاديات الصيد", "Hunting economics"), tx("أنظمة المعدل", "Rate regimes"), tx("عشوائية التيكات", "Tick randomness")]}
            rows={syms.map(([sym, v]) => [
              <button className="text-start font-semibold text-accent" onClick={() => setSel(sym)}>{v.display_name}</button>,
              v.ticks?.economics?.hold ? <span className="font-mono text-xs">{fmtNum(v.ticks.economics.hold.per_day_pct, 3)} {fmtCI(v.ticks.economics.hold.per_day_ci95?.[0], v.ticks.economics.hold.per_day_ci95?.[1], 3)}</span> : "—",
              v.m1?.economics_hold ? <span className="font-mono text-xs">{fmtNum(v.m1.economics_hold.per_day_pct, 3)} {fmtCI(v.m1.economics_hold.per_day_ci95?.[0], v.m1.economics_hold.per_day_ci95?.[1], 3)}</span> : "—",
              <div className="max-w-[220px]"><VPill v={v.m1?.dispersion?.verdict || v.ticks?.dispersion?.verdict} /></div>,
              <div className="max-w-[220px]"><VPill v={v.ticks?.economics?.verdict} /></div>,
              <div className="max-w-[220px]"><VPill v={v.m1?.regimes?.verdict} /></div>,
              <div className="max-w-[220px]"><VPill v={v.ticks?.randomness?.verdict} /></div>,
            ])} />
          <p className="mt-2 text-[11px] text-muted">
            {tx(`"الاحتفاظ الدائم" = البقاء في اتجاه الانفجار طوال الوقت (شراء Boom / بيع Crash) قبل السبريد وتكاليف التمويل. سالب بثقة = الصيد خاسر رياضيًا على المدى الطويل مهما كان التوقيت إلا إذا وُجدت ثغرة توقيت. تكلفة الصفقة المفترضة في الاستراتيجيات: ${h.cost_pct_per_trade}%.`,
                `"Always-hold" = staying in the spike direction all the time (long Boom / short Crash) before spread and financing. Confidently negative = hunting loses in the long run unless a timing weakness exists. Assumed cost per trade in strategies: ${h.cost_pct_per_trade}%.`)}
          </p>
        </Card>
      )}

      {h && (
        <Card title={tx("هل ينبئ انفجار مؤشر بانفجار مؤشر آخر؟", "Does one index's spike announce another's?")} right={
          <Select value={llRes} onChange={setLlRes} options={[{ value: "ticks", label: tx("تيكات (ثوانٍ)", "Ticks (seconds)") }, { value: "m1", label: tx("دقيقة (تاريخ طويل)", "1-minute (long history)") }]} />}>
          {!ll || ll.status !== "ok" ? <Empty>{tx("بيانات غير كافية (يلزم مؤشران على الأقل بفترة مشتركة كافية)", "Insufficient data (needs at least two indices with enough common history)")}</Empty> : (
            <>
              <div className="mb-2"><VPill v={ll.verdict} /></div>
              <div className="mb-2 text-xs text-muted">{tx("أزواج", "Pairs")}: {ll.pairs} · {tx("اختبارات", "tests")}: {ll.tests.length} · {tx("الفترة المشتركة", "common period")}: {fmtNum(ll.period_seconds / 86400, 1)} {tx("يوم", "d")} · {tx("اختبار الإزاحة الدائرية + FDR", "circular-shift test + FDR")}</div>
              <Table dense head={[tx("القائد", "Leader"), tx("التابع", "Follower"), tx("التأخر (ث)", "Lag (s)"), tx("ملاحظ", "Observed"), tx("متوقع", "Expected"), t("lift"),
                tx("P(تابع | قائد)", "P(follow | leader)"), tx("الأساس", "Baseline"), "p", "q", ""]}
                rows={ll.tests.slice(0, 15).map((r: any) => [r.leader, r.follower, r.lag_sec, fmtInt(r.observed), fmtNum(r.expected, 1), ltr(`×${fmtNum(r.lift, 2)}`),
                  fmtPct(r.p_follow_given_leader, 1), fmtPct(r.p_follow_baseline, 1), fmtNum(r.p_value, 4), fmtNum(r.q_value, 3),
                  r.significant && r.lift > 1 ? <Pill tone="#22c55e">{tx("دال", "significant")}</Pill> : null])} />
            </>
          )}
        </Card>
      )}

      {s && (
        <Card title={`${s.display_name} — ${tx("التفاصيل", "details")}`} right={
          <Select value={sel} onChange={setSel} options={syms.map(([k, v]) => ({ value: k, label: v.display_name }))} />}>
          <div className="space-y-5">
            {[["ticks", tx("تيكات", "ticks")], ["m1", tx("دقيقة", "1-minute")]].map(([k, label]) => s[k]?.dispersion?.tests?.length ? (
              <div key={k}>
                <h3 className="mb-1 text-sm font-semibold">{tx("1) اختبار الحصة", "1) Quota test")} ({label}) — <VPill v={s[k].dispersion.verdict} /></h3>
                <Table dense head={[tx("النافذة", "Window"), tx("نوافذ", "Blocks"), tx("متوسط العدد", "Mean count"), tx("التشتت (1 = عشوائي)", "Dispersion (1 = random)"), "p", "q"]}
                  rows={s[k].dispersion.tests.map((r: any) => [r.window, fmtInt(r.blocks), fmtNum(r.mean, 2),
                    <span style={{ color: r.significant ? (r.dispersion < 1 ? "#22c55e" : "#f59e0b") : undefined }}>{fmtNum(r.dispersion, 3)}</span>, fmtNum(r.p_value, 4), fmtNum(r.q_value, 3)])} />
              </div>) : null)}

            {s.ticks?.economics?.status === "ok" && (() => {
              const e = s.ticks.economics;
              const strat = (kind: string, rows: any[]) => (
                <Table dense head={[tx("الانتظار (×الفاصل)", "Wait (×gap)"), tx("الاحتفاظ (×الفاصل)", "Hold (×gap)"), tx("صفقات", "Trades"), tx("متوسط %", "Mean %"), "95% CI", tx("فوز", "Win"), tx("%/يوم", "%/day")]}
                  rows={rows.map((g: any) => [g.wait_x_gap, g.hold_x_gap, fmtInt(g.all.trades), fmtNum(g.all.mean_pct, 4), fmtCI(g.all.mean_ci95?.[0], g.all.mean_ci95?.[1], 4),
                    fmtPct(g.all.win_rate, 1), fmtNum(g.all.per_day_pct, 3)])} key={kind} />);
              const oos = (k: string) => e[k]?.out_of_sample;
              return (
                <div>
                  <h3 className="mb-1 text-sm font-semibold">{tx("4) اقتصاديات الصيد", "4) Hunting economics")} — <VPill v={e.verdict} /></h3>
                  <div className="mb-2 text-xs text-muted">
                    {tx("تفكيك القيمة المتوقعة لكل تيك", "Expected value per tick")}: {fmtNum(e.decomposition.spikes_per_obs * 1000, 3)} {tx("انفجار/1000", "spikes/1000")} × {fmtNum(e.decomposition.mean_spike_pct, 3)}% {tx("متوسط الانفجار", "avg spike")} + {tx("الانحدار", "drift")} {fmtNum(e.decomposition.mean_drift_pct_per_obs, 5)}% = <b>{fmtNum(e.decomposition.ev_pct_per_obs, 6)}%</b>
                  </div>
                  <div className="space-y-4">
                    {(["catch", "fade"] as const).map((k) => (
                      <div key={k}>
                        <div className="mb-1 text-xs font-semibold">{k === "catch" ? tx("الصيد: الدخول بعد انتظار حتى الانفجار التالي أو انتهاء المدة", "Catch: enter after a wait, exit at next spike or time-out") : tx("عكس الانحدار بعد الانفجار، الخروج عند الانفجار التالي أو انتهاء المدة", "Fade the drift after a spike, exit at next spike or time-out")}</div>
                        {strat(k, e[k].grid)}
                        <div className="mt-1 text-xs">{tx("المختار على النصف الأول", "Chosen on first half")}: {ltr(`wait ×${e[k].chosen_on_first_half?.wait_x_gap ?? "—"}, hold ×${e[k].chosen_on_first_half?.hold_x_gap ?? "—"}`)} → {tx("النصف الثاني", "second half")}: {fmtNum(oos(k)?.mean_pct, 4)}% {fmtCI(oos(k)?.mean_ci95?.[0], oos(k)?.mean_ci95?.[1], 4)} {oos(k)?.positive_with_confidence ? <Pill tone="#22c55e">{tx("موجب بثقة", "positive with confidence")}</Pill> : <Pill tone="#8b95a7">{tx("غير مثبت", "not proven")}</Pill>}</div>
                      </div>
                    ))}
                  </div>
                  <p className="mt-1 text-[11px] text-muted">{tx("إذا كانت الانفجارات عديمة الذاكرة فلن يتحسن متوسط الصفقة مع زيادة الانتظار؛ ارتفاعه الواضح مع الانتظار علامة على حصة.", "If spikes are memoryless, waiting longer does not improve the average trade; a clear rise with waiting is a sign of a quota.")}</p>
                </div>);
            })()}

            {s.m1?.regimes?.tests?.length > 0 && (
              <div>
                <h3 className="mb-1 text-sm font-semibold">{tx("3) أنظمة المعدل (تاريخ طويل)", "3) Rate regimes (long history)")} — <VPill v={s.m1.regimes.verdict} /></h3>
                <Table dense head={[tx("الاختبار", "Test"), "p", "q", ""]} rows={s.m1.regimes.tests.map((r: any) => [r.test, fmtNum(r.p_value, 4), fmtNum(r.q_value, 3), r.significant ? <Pill tone="#22c55e">{tx("دال", "significant")}</Pill> : null])} />
              </div>
            )}

            {s.ticks?.randomness?.status === "ok" && (
              <div>
                <h3 className="mb-1 text-sm font-semibold">{tx("5) عشوائية التيكات بين الانفجارات", "5) Randomness of ticks between spikes")} — <VPill v={s.ticks.randomness.verdict} /></h3>
                <Table dense head={[tx("الاختبار", "Test"), "p", "q", ""]} rows={s.ticks.randomness.tests.map((r: any) => [r.test, fmtNum(r.p_value, 4), fmtNum(r.q_value, 3), r.significant ? <Pill tone="#f59e0b">{tx("دال", "significant")}</Pill> : null])} />
                <div className="mt-1 text-xs text-muted">{tx("أحجام خطوات مختلفة", "Distinct step sizes")}: {fmtInt(s.ticks.randomness.distinct_step_sizes)} · kurtosis {fmtNum(s.ticks.randomness.kurtosis, 2)} · n {fmtInt(s.ticks.randomness.n)}</div>
              </div>
            )}
          </div>
        </Card>
      )}
    </div>
  );
}
