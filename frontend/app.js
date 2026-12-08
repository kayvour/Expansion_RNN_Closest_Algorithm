const NS = "http://www.w3.org/2000/svg";

const scenarios = {
  case1: {
    points: [
      { name: "A", x: 90, y: 390 },
      { name: "B", x: 180, y: 290 },
      { name: "C", x: 135, y: 150 },
      { name: "D", x: 560, y: 390 },
      { name: "E", x: 620, y: 290 },
      { name: "F", x: 565, y: 150 }
    ],
    seeds: [0, 4]
  },
  case2: {
    points: [
      { name: "A", x: 90, y: 390 },
      { name: "B", x: 180, y: 290 },
      { name: "C", x: 135, y: 150 },
      { name: "D", x: 560, y: 390 },
      { name: "E", x: 620, y: 290 },
      { name: "F", x: 565, y: 150 }
    ],
    seeds: [5, 2, 0, 3]
  },
  fig2: {
    points: [
      { name: "A", x: 110, y: 250 },
      { name: "B", x: 260, y: 250 },
      { name: "C", x: 420, y: 250 },
      { name: "D", x: 570, y: 250 }
    ],
    seeds: [1, 3]
  }
};

const svg = document.getElementById("graph");
const scenarioSelect = document.getElementById("scenario");
const stepTitle = document.getElementById("stepTitle");
const stepText = document.getElementById("stepText");
const stepNumber = document.getElementById("stepNumber");
const clusterList = document.getElementById("clusterList");

let current = null;
let stepIndex = 0;
let playTimer = null;

function makeSvg(tag, attrs = {}) {
  const element = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

function nearestNeighbors(points) {
  return points.map((point, i) => {
    let nearest = -1;
    let distance = Infinity;
    points.forEach((other, j) => {
      if (i === j) return;
      const candidate = Math.hypot(point.x - other.x, point.y - other.y);
      if (candidate < distance) {
        distance = candidate;
        nearest = j;
      }
    });
    return nearest;
  });
}

function buildSteps(scenario) {
  const points = scenario.points;
  const nearest = nearestNeighbors(points);
  const reverse = Array.from({ length: points.length }, () => []);
  nearest.forEach((target, source) => reverse[target].push(source));

  const steps = [{
    title: "Build the 1-NNG",
    text: `Each point points to its single closest neighbor. A dashed RNN arrow means the target has predecessor(s).`,
    seed: null,
    expansion: [],
    augmented: [],
    outliers: [],
    clusters: [],
    highlightNearest: []
  }];

  const assigned = new Set();
  const clusters = [];
  let clusterId = 0;

  for (const seed of scenario.seeds) {
    if (assigned.has(seed)) continue;

    assigned.add(seed);
    const cluster = new Set([seed]);
    const expansion = [];
    const queue = [seed];
    steps.push({
      title: `Choose seed ${points[seed].name}`,
      text: `${points[seed].name} is selected uniformly from the currently unassigned points.`,
      seed,
      expansion: [],
      augmented: [],
      outliers: [],
      clusters: [],
      highlightNearest: []
    });

    while (queue.length) {
      const currentPoint = queue.pop();
      for (const reverseNeighbor of reverse[currentPoint]) {
        if (!assigned.has(reverseNeighbor)) {
          assigned.add(reverseNeighbor);
          cluster.add(reverseNeighbor);
          expansion.push(reverseNeighbor);
          queue.push(reverseNeighbor);
        }
      }
    }

    if (expansion.length) {
      steps.push({
        title: `Expand through reverse neighbors`,
        text: `Starting from ${points[seed].name}, the demo absorbs ${expansion.map(i => points[i].name).join(", ")} through RNN links.`,
        seed,
        expansion,
        augmented: [],
        outliers: [],
        clusters: [],
        highlightNearest: []
      });
    }

    const closest = nearest[seed];
    const augmented = [];
    if (!assigned.has(closest)) {
      assigned.add(closest);
      cluster.add(closest);
      augmented.push(closest);
    }

    if (augmented.length) {
      steps.push({
        title: `Augment with ${points[augmented[0]].name}`,
        text: `${points[seed].name}'s closest point is ${points[closest].name}. It is added once, but it is not recursively expanded.`,
        seed,
        expansion,
        augmented,
        outliers: [],
        clusters: [],
        highlightNearest: [seed, closest]
      });
    }

    if (cluster.size === 1) {
      const outlier = [...cluster][0];
      steps.push({
        title: `${points[outlier].name} is an outlier`,
        text: "The final component has only one point, so it is labeled -1.",
        seed,
        expansion,
        augmented,
        outliers: [outlier],
        clusters: [...clusters],
        highlightNearest: []
      });
    } else {
      clusters.push({ id: clusterId++, members: [...cluster].sort((a, b) => a - b) });
      steps.push({
        title: `Create cluster ${clusterId}`,
        text: `The final component contains ${[...cluster].map(i => points[i].name).join(", ")}.`,
        seed,
        expansion,
        augmented,
        outliers: [],
        clusters: clusters.map(cluster => ({ ...cluster })),
        highlightNearest: []
      });
    }
  }

  for (let i = 0; i < points.length; i++) {
    if (!assigned.has(i)) {
      assigned.add(i);
      steps.push({
        title: `${points[i].name} is an outlier`,
        text: "This point remained singleton at the end of the remaining seed process.",
        seed: i,
        expansion: [],
        augmented: [],
        outliers: [i],
        clusters: clusters.map(cluster => ({ ...cluster })),
        highlightNearest: []
      });
    }
  }

  steps.push({
    title: "Complete",
    text: `Every point is labeled. The demo found ${clusters.length} cluster(s) and ${points.length - clusters.reduce((sum, cluster) => sum + cluster.members.length, 0)} singleton outlier(s).`,
    seed: null,
    expansion: [],
    augmented: [],
    outliers: [...Array(points.length).keys()].filter(i => !clusters.some(cluster => cluster.members.includes(i))),
    clusters: clusters.map(cluster => ({ ...cluster })),
    highlightNearest: []
  });

  return { points, nearest, reverse, steps };
}

function reset() {
  stopPlay();
  stepIndex = 0;
  current = buildSteps(scenarios[scenarioSelect.value]);
  render();
}

function stopPlay() {
  if (playTimer) clearInterval(playTimer);
  playTimer = null;
  document.getElementById("play").textContent = "Play";
}

function advance() {
  if (!current) return;
  if (stepIndex < current.steps.length - 1) {
    stepIndex++;
    render();
  } else {
    stopPlay();
  }
}

function render() {
  svg.replaceChildren();
  const { points, nearest, reverse, steps } = current;
  const step = steps[stepIndex];

  const clusterByPoint = new Map();
  step.clusters.forEach(cluster => {
    cluster.members.forEach(member => clusterByPoint.set(member, cluster.id));
  });
  const clusterColors = ["#65aef2", "#79d6a7", "#b197fc", "#f6a85f"];

  const arrow = makeSvg("defs");
  arrow.innerHTML = `<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#69758d"/></marker>`;
  svg.appendChild(arrow);

  points.forEach((point, i) => {
    const target = points[nearest[i]];
    const edge = makeSvg("line", {
      x1: point.x,
      y1: point.y,
      x2: target.x,
      y2: target.y,
      stroke: step.highlightNearest.includes(i) ? "#f6a85f" : "#69758d",
      "stroke-width": step.highlightNearest.includes(i) ? 3 : 1.5,
      "stroke-dasharray": reverse[i] && reverse[i].length ? "7 5" : "none",
      "marker-end": "url(#arrow)",
      opacity: stepIndex === 0 ? 0.7 : 0.38
    });
    svg.appendChild(edge);
  });

  points.forEach((point, i) => {
    let fill = "#dfe5ef";
    if (step.seed === i) fill = "#65aef2";
    if (step.expansion.includes(i)) fill = "#79d6a7";
    if (step.augmented.includes(i)) fill = "#f6a85f";
    if (step.outliers.includes(i)) fill = "#ef7b84";
    if (clusterByPoint.has(i)) fill = clusterColors[clusterByPoint.get(i) % clusterColors.length];

    const circle = makeSvg("circle", {
      cx: point.x,
      cy: point.y,
      r: 24,
      fill,
      stroke: step.seed === i ? "#d8efff" : "#10131a",
      "stroke-width": step.seed === i ? 4 : 3
    });
    svg.appendChild(circle);

    const label = makeSvg("text", {
      x: point.x,
      y: point.y + 6,
      fill: "#10131a",
      "font-size": 18,
      "font-weight": 800,
      "text-anchor": "middle",
      "pointer-events": "none"
    });
    label.textContent = point.name;
    svg.appendChild(label);

    const nnLabel = makeSvg("text", {
      x: point.x,
      y: point.y + 43,
      fill: "#aab2c2",
      "font-size": 11,
      "text-anchor": "middle"
    });
    nnLabel.textContent = `NN(${points[nearest[i]].name})`;
    svg.appendChild(nnLabel);
  });

  stepNumber.textContent = `Step ${stepIndex} of ${steps.length - 1}`;
  stepTitle.textContent = step.title;
  stepText.textContent = step.text;

  if (!step.clusters.length) {
    clusterList.textContent = "No clusters yet";
  } else {
    clusterList.innerHTML = "";
    step.clusters.forEach(cluster => {
      const row = document.createElement("div");
      row.className = "cluster-row";
      row.innerHTML = `<span>Cluster ${cluster.id}</span><strong>${cluster.members.map(i => points[i].name).join(", ")}</strong>`;
      clusterList.appendChild(row);
    });
  }
}

document.getElementById("reset").addEventListener("click", reset);
document.getElementById("step").addEventListener("click", advance);
document.getElementById("play").addEventListener("click", event => {
  if (playTimer) {
    stopPlay();
    return;
  }
  event.currentTarget.textContent = "Pause";
  playTimer = setInterval(advance, 1100);
});
scenarioSelect.addEventListener("change", reset);

reset();
