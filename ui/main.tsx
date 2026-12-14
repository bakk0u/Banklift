import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
declare const Plotly: any, D: any;
type Row = Record<string, any>;
const pages = [
  "Overview",
  "Optimizer",
  "Causal effects",
  "Model lab",
  "Drift replay",
  "Profile explorer",
];
const labels = [
  "What does targeting add?",
  "Allocate a limited budget",
  "Compare contact policies",
  "Which model wins?",
  "Replay historical batches",
  "Explore a model prediction",
];
const colors = [
  "#067461",
  "#d77234",
  "#808b9d",
  "#594cac",
  "#208ab3",
  "#932864",
  "#667b23",
];
const fmt = (x: number, n = 2) => x.toFixed(n),
  pct = (x: number) => fmt(100 * x) + "%";
const title = (x: string) => (x === "Forest" ? "Causal forest" : x);
function Plot({
  series,
  x,
  y,
  zero = false,
}: {
  series: Row[];
  x: string;
  y: string;
  zero?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!;
    Plotly.react(
      el,
      series.map((s, i) => ({
        type: "scatter",
        mode: "lines",
        line: { width: 3, color: colors[i] },
        ...s,
      })),
      {
        autosize: true,
        height: 310,
        margin: { t: 16, l: 63, r: 24, b: 85 },
        font: { family: "Arial", color: "#45585d" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        hovermode: "x unified",
        legend: { orientation: "h", y: -0.29 },
        xaxis: { title: { text: x }, gridcolor: "#edf0ed" },
        yaxis: {
          title: { text: y },
          gridcolor: "#e4ebe9",
          rangemode: zero ? "tozero" : "normal",
        },
      },
      { responsive: true, displayModeBar: false },
    );
    return () => Plotly.purge(el);
  }, [series]);
  return <div ref={ref} />;
}
function Stats({ rows }: { rows: any[][] }) {
  return (
    <div className="stats">
      {rows.map(([t, v, d]) => (
        <article key={t}>
          <small>{t}</small>
          <strong>{v}</strong>
          <span>{d}</span>
        </article>
      ))}
    </div>
  );
}
function Table({ head, rows }: { head: string[]; rows: any[][] }) {
  return (
    <div className="table">
      <table>
        <thead>
          <tr>
            {head.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Pick({
  name,
  values,
  value,
  set,
}: {
  name: string;
  values: any[];
  value: any;
  set: any;
}) {
  return (
    <label>
      {name}
      <select
        value={value}
        onChange={(e) =>
          set(
            typeof value === "number" ? Number(e.target.value) : e.target.value,
          )
        }
      >
        {values.map((v) => (
          <option key={v}>{v}</option>
        ))}
      </select>
    </label>
  );
}
function Overview() {
  const [q, set] = useState(10);
  const a = D.capacity.filter((r: Row) => r.capacity === q);
  return (
    <>
      <div className="lead">
        <small>01 / Portuguese banking · observed outcomes</small>
        <h2>
          At 10% capacity, logistic regression found 436 subscribers. A simple
          history rule found about 432.
        </h2>
        <p>
          The data cannot establish that the extra modeling pays off. Both
          rankings substantially beat random selection.
        </p>
      </div>
      <section>
        <h3>Historical subscribers captured</h3>
        <label>
          Contact capacity · {q}% &nbsp; / &nbsp;{" "}
          {a[0].selected.toLocaleString()} of 6,178 records
          <input
            type="range"
            min="5"
            max="50"
            value={q}
            onChange={(e) => set(+e.target.value)}
          />
        </label>
        {a.map((r: Row, i: number) => (
          <div className="bar" key={r.model}>
            {r.model}
            <div>
              <i style={{ width: pct(r.recall), background: colors[i] }} />
            </div>
            <b>{fmt(r.hits, 1)}</b>
            <b>{fmt(r.lift)}×</b>
          </div>
        ))}
        <p>
          Bars show the share of 2,376 subscribers captured. The last column
          gives lift over random. Counts average cutoff ties. History
          prioritizes past campaign successes and was added after the initial
          analysis.
        </p>
      </section>
      <section>
        <small>02 / Separate experiment · retail email</small>
        <h3>Did the message cause additional purchases?</h3>
        <p>
          Email assignment increased conversions on average. At a 10% cap, the
          uplift model’s advantage over a response model remains uncertain. See
          Causal effects for the randomized comparison.
        </p>
      </section>
    </>
  );
}
function Optimize() {
  const [budget, B] = useState(100),
    [limit, L] = useState(1920),
    [value, V] = useState(50);
  const a = D.scenarios.filter(
    (r: Row) => r.budget === budget && r.limit === limit && r.value === value,
  );
  return (
    <>
      <section>
        <h3>Hillstrom · scenario assumptions</h3>
        <div className="controls">
          <Pick name="Budget" value={budget} values={[50, 100, 150]} set={B} />
          <Pick
            name="Maximum contacts"
            value={limit}
            values={[960, 1920, 3840]}
            set={L}
          />
          <Pick
            name="Value per conversion"
            value={value}
            values={[10, 50, 100]}
            set={V}
          />
        </div>
        <p>
          Illustrative units. Contact costs are 0.04, 0.10 and 0.07 for Web,
          Phone and Multichannel purchase histories. Each group is capped at
          850. The intervention is always email.
        </p>
      </section>
      <Stats
        rows={[
          ["Allocated", a[0].n, "of 19,200 eligible"],
          ["Budget used", pct(a[0].cost / budget), "MILP solution"],
          [
            "Forecast advantage",
            fmt(a[0].forecast - a[1].forecast),
            "units over greedy",
          ],
        ]}
      />
      <section>
        <h3>Predictions versus test estimates</h3>
        <Table
          head={[
            "Allocation",
            "Contacts",
            "Cost",
            "Forecast net",
            "Estimated net",
          ]}
          rows={a.map((r: Row) => [
            r.method,
            r.n,
            fmt(r.cost),
            fmt(r.forecast),
            fmt(r.estimate),
          ])}
        />
        <p>
          Net totals use predicted effects for optimization and held-out doubly
          robust estimates for evaluation. At the default settings the estimated
          gain over greedy is 12.26 per 1,000, with a 95% interval of −24.12 to
          51.20. No measured profit is implied.
        </p>
      </section>
    </>
  );
}
function Effects() {
  const [ep, set] = useState("conversion");
  const c = D.effects[ep],
    a = c.find((r: Row) => r.policy === "uplift minus response");
  return (
    <>
      <div className="lead">
        <small>Randomized retail email · 19,200 test records</small>
        <h2>Only 20 purchases occurred where the shortlists differed.</h2>
        <p>
          The forest and CatBoost selected 1,097 of the same 1,920 people. The
          experiment cannot resolve a small difference between policies.
        </p>
      </div>
      <section>
        <Pick
          name="Outcome per 1,000 eligible"
          values={["conversion", "visit", "spend"]}
          value={ep}
          set={set}
        />
        <h3>
          Forest minus CatBoost &nbsp; {fmt(a.estimate)} &nbsp; [{fmt(a.low)},{" "}
          {fmt(a.high)}]
        </h3>
        <Table
          head={["Policy", "DR", "95% interval", "IPW"]}
          rows={c
            .filter((r: Row) =>
              [
                "Forest",
                "CatBoost",
                "Random",
                "All",
                "uplift minus response",
              ].includes(r.policy),
            )
            .map((r: Row) => [
              title(r.policy),
              fmt(r.estimate),
              fmt(r.low) + " to " + fmt(r.high),
              fmt(r.ipw),
            ])}
        />
        <p>
          Every policy except All uses a 10% cap. DR combines outcome
          predictions and assignment weights. IPW uses assignment weights alone.
          Spend is in recorded currency units. Only conversion at 10% was
          primary.
        </p>
      </section>
      <section>
        <h3>Conversion gain over no contact</h3>
        <Plot
          x="Capacity (%)"
          y="Gain per 1,000"
          series={["Forest", "CatBoost", "Random"].map((k) => ({
            name: title(k),
            x: Array.from({ length: 101 }, (_, i) => i),
            y: D.gains
              .filter((r: Row) => r.model === (k === "Random" ? "Forest" : k))
              .map((r: Row) => (k === "Random" ? r.random : r.gain)),
          }))}
        />
      </section>
    </>
  );
}
function Lab() {
  const [mode, set] = useState("Email");
  return (
    <section>
      <Pick name="Study" values={["Email", "Bank"]} value={mode} set={set} />
      {mode === "Email" ? (
        <>
          <h3>Validation selection and test performance</h3>
          <Table
            head={["Model", "Validation", "Test", "AUUC", "Qini"]}
            rows={D.ranking.map((r: Row) => [
              title(r.model),
              fmt(D.selection.winners[r.model].value, 3),
              fmt(r.uplift10 * 100, 3),
              fmt(r.auuc, 3),
              fmt(r.qini, 3),
            ])}
          />
          <p>
            Validation and test columns show incremental conversions per 1,000
            eligible at 10%. Forest and CatBoost were chosen on validation.
            Changing the winner after seeing test scores would bias the
            comparison.
          </p>
          <h3>All 14 validation runs</h3>
          <Table
            head={["Family", "Setting", "Gain per 1,000"]}
            rows={D.selection.trials.map((r: Row) => [
              r.family,
              r.setting,
              fmt(r.validation, 3),
            ])}
          />
        </>
      ) : (
        <>
          <h3>Bank holdout · 6,178 records</h3>
          <Table
            head={["Model", "Lift", "AP", "ROC AUC", "Brier ↓"]}
            rows={D.scores.map((r: Row) => [
              r.model,
              ...[r.lift, r.ap, r.auc, r.brier].map((x) => fmt(x, 3)),
            ])}
          />
          <p>
            Calibration increased Brier loss as subscription rates shifted. A
            separate leakage test inflated forward validation lift from 1.73× to
            3.57× by adding call duration.
          </p>
        </>
      )}
    </section>
  );
}
function Drift() {
  const [j, set] = useState(11),
    [play, P] = useState(false);
  useEffect(() => {
    if (!play) return;
    if (j === 20) {
      P(false);
      return;
    }
    const id = setTimeout(() => set(j + 1), 850);
    return () => clearTimeout(id);
  }, [j, play]);
  const a = D.replay.filter((r: Row) => r.method === "Triggered").slice(0, j),
    r = a[j - 1];
  return (
    <>
      <section>
        <div className="controls">
          <button
            onClick={() => {
              if (j === 20) set(1);
              P(!play);
            }}
          >
            {play ? "Pause" : "▶ Play"}
          </button>
          <b>Batch {j} / 20</b>
          <input
            type="range"
            min="1"
            max="20"
            value={j}
            onChange={(e) => set(+e.target.value)}
          />
        </div>
        <Plot
          x="Batch · 1,000 records each"
          y="Rate (%)"
          series={["rate", "score"].map((k, i) => ({
            name: i ? "Triggered model" : "Observed",
            mode: "lines+markers",
            x: a.map((r: Row) => r.batch),
            y: a.map((r: Row) => 100 * r[k]),
          }))}
        />
        <p>
          One batch of label delay. The replay reveals outcomes retrospectively.
          Current labels never select the challenger.
        </p>
      </section>
      <Stats
        rows={[
          ["Score PSI", fmt(r.psi, 3), "Alert above 0.20"],
          ["Decision", r.action, "Triggered strategy"],
          ["Lift", fmt(r.lift) + "×", "Within batch"],
        ]}
      />
      <section>
        <h3>Across all 20 batches</h3>
        <Table
          head={["Strategy", "Lift", "Brier ↓", "ECE ↓", "Refits"]}
          rows={D.strategies.map((r: Row) => [
            r.method,
            fmt(r.lift),
            fmt(r.brier, 3),
            fmt(r.ece, 3),
            r.fits,
          ])}
        />
      </section>
    </>
  );
}
function Profile() {
  const [c, C] = useState("Web"),
    [h, H] = useState(250),
    [m, M] = useState(4);
  const a = D.profiles.filter((r: Row) => r.history === h && r.channel === c),
    p = a[m - 1];
  return (
    <>
      <section>
        <h3>Synthetic retail profile</h3>
        <div className="controls">
          <Pick
            name="Prior channel"
            values={["Web", "Phone", "Multichannel"]}
            value={c}
            set={C}
          />
          <Pick
            name="Spend history"
            value={h}
            values={[50, 250, 750]}
            set={H}
          />
          <Pick
            name="Months since order"
            value={m}
            values={Array.from({ length: 12 }, (_, i) => i + 1)}
            set={M}
          />
        </div>
        <p>
          Urban, returning buyer with prior purchases in both categories. Change
          one input to see model sensitivity. The profile is hypothetical.
        </p>
      </section>
      <Stats
        rows={[
          ["Response", pct(p.response), "CatBoost · with email"],
          [
            "Estimated effect",
            fmt(p.effect * 100) + " pp",
            "Forest · assignment effect",
          ],
          ["Scope", "Research", "Individual effect unknown"],
        ]}
      />
      <section>
        <h3>How recency changes the estimate</h3>
        <Plot
          x="Months since purchase"
          y="Effect in percentage points"
          series={[
            {
              name: c,
              x: a.map((r: Row) => r.recency),
              y: a.map((r: Row) => r.effect * 100),
              mode: "lines+markers",
            },
          ]}
        />
        <p>
          Variation reflects model associations. It does not show that changing
          purchase history causes a change in response.
        </p>
      </section>
    </>
  );
}
function App() {
  const [i, set] = useState(0);
  const View = [Overview, Optimize, Effects, Lab, Drift, Profile][i];
  return (
    <>
      <header>
        <div className="brand">
          <em>↗</em> BankLift <small>02</small>
        </div>
        <span>ANAS BAKKOURY &nbsp; / &nbsp; ML RESEARCH</span>
      </header>
      <main>
        <nav>
          {pages.map((p, j) => (
            <button
              key={p}
              className={j === i ? "on" : ""}
              onClick={() => set(j)}
            >
              {p}
            </button>
          ))}
        </nav>
        <article className="content">
          <small>
            {i === 0 || i === 4
              ? "BANK MARKETING"
              : i === 3
                ? "MODEL COMPARISON"
                : "RETAIL EMAIL TRIAL"}{" "}
            &nbsp; / &nbsp; 0{i + 1}
          </small>
          <h1>{labels[i]}</h1>
          <View />
          <footer>
            BankLift · UCI Bank Marketing and Hillstrom email challenge ·
            Offline study
          </footer>
        </article>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
