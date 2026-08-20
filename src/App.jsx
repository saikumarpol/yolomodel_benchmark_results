import { useEffect, useState } from 'react';
import * as ort from 'onnxruntime-web/webgpu';
import * as XLSX from 'xlsx';
import './App.css';

/* ============================================================
   YOLO11 MODELS
   ============================================================ */

const YOLO11_MODELS = [
  {
    name: 'YOLO11n',
    path: '/models/yolo11n.onnx',
  },
  {
    name: 'YOLO11s',
    path: '/models/yolo11s.onnx',
  },
  {
    name: 'YOLO11m',
    path: '/models/yolo11m.onnx',
  },
  {
    name: 'YOLO11l',
    path: '/models/yolo11l.onnx',
  },
  {
    name: 'YOLO11x',
    path: '/models/yolo11x.onnx',
  },
];

/* ============================================================
   YOLO26 MODELS
   ============================================================ */

const YOLO26_MODELS = [
  {
    name: 'YOLO26n',
    path: '/models/yolo26n.onnx',
  },
  {
    name: 'YOLO26s',
    path: '/models/yolo26s.onnx',
  },
  {
    name: 'YOLO26m',
    path: '/models/yolo26m.onnx',
  },
  {
    name: 'YOLO26l',
    path: '/models/yolo26l.onnx',
  },
  {
    name: 'YOLO26x',
    path: '/models/yolo26x.onnx',
  },
];

/* ============================================================
   CONFIGURATION
   ============================================================ */

const EXECUTION_PROVIDER = 'webgpu';

const INPUT_SIZE = 640;

const WARMUP_RUNS = 5;

const BENCHMARK_RUNS = 30;

const HISTORY_KEY = 'yolo_webgpu_benchmark_history_v2';

/* ============================================================
   MEMORY HELPERS
   ============================================================ */

function bytesToMB(bytes) {
  return bytes / (1024 * 1024);
}

function getJSHeapUsedBytes() {
  if (
    typeof performance !== 'undefined' &&
    performance.memory &&
    typeof performance.memory.usedJSHeapSize === 'number'
  ) {
    return performance.memory.usedJSHeapSize;
  }

  return null;
}

function getMemoryInfo() {
  const usedBytes = getJSHeapUsedBytes();

  if (usedBytes === null) {
    return {
      usedBytes: null,
      usedMB: null,
    };
  }

  return {
    usedBytes,
    usedMB: bytesToMB(usedBytes),
  };
}

function tryGC() {
  if (
    typeof window !== 'undefined' &&
    typeof window.gc === 'function'
  ) {
    window.gc();
  }
}

/* ============================================================
   DEVICE DETECTION
   ============================================================ */

function detectDeviceName() {
  if (typeof navigator === 'undefined') {
    return 'Unknown Device';
  }

  const ua = navigator.userAgent || '';

  if (/iPhone/i.test(ua)) {
    return 'iPhone';
  }

  if (/iPad/i.test(ua)) {
    return 'iPad';
  }

  if (/Android/i.test(ua)) {
    const match = ua.match(/Android[^;]*;\s*([^;)]+)/i);

    if (match && match[1]) {
      return match[1].trim();
    }

    return 'Android Device';
  }

  if (/Macintosh|Mac OS X/i.test(ua)) {
    return 'Mac';
  }

  if (/Windows/i.test(ua)) {
    return 'Windows PC';
  }

  if (/Linux/i.test(ua)) {
    return 'Linux PC';
  }

  return 'Unknown Device';
}

/* ============================================================
   BROWSER DETECTION
   ============================================================ */

function detectBrowserName() {
  if (typeof navigator === 'undefined') {
    return 'Unknown Browser';
  }

  const ua = navigator.userAgent || '';

  if (/Edg\//i.test(ua)) {
    return 'Microsoft Edge';
  }

  if (/OPR\//i.test(ua)) {
    return 'Opera';
  }

  if (/Chrome\//i.test(ua)) {
    return 'Google Chrome';
  }

  if (/Firefox\//i.test(ua)) {
    return 'Mozilla Firefox';
  }

  if (
    /Safari\//i.test(ua) &&
    !/Chrome\//i.test(ua) &&
    !/Chromium\//i.test(ua)
  ) {
    return 'Safari';
  }

  return 'Unknown Browser';
}

/* ============================================================
   OS DETECTION
   ============================================================ */

function detectOS() {
  if (typeof navigator === 'undefined') {
    return 'Unknown';
  }

  const ua = navigator.userAgent || '';

  if (/Windows/i.test(ua)) {
    return 'Windows';
  }

  if (/Macintosh|Mac OS X/i.test(ua)) {
    return 'macOS';
  }

  if (/Android/i.test(ua)) {
    return 'Android';
  }

  if (/iPhone|iPad/i.test(ua)) {
    return 'iOS';
  }

  if (/Linux/i.test(ua)) {
    return 'Linux';
  }

  return 'Unknown';
}

/* ============================================================
   BROWSER VERSION
   ============================================================ */

function detectBrowserVersion() {
  if (typeof navigator === 'undefined') {
    return 'Unknown';
  }

  const ua = navigator.userAgent || '';

  const patterns = [
    /Edg\/([\d.]+)/i,
    /OPR\/([\d.]+)/i,
    /Chrome\/([\d.]+)/i,
    /Firefox\/([\d.]+)/i,
    /Version\/([\d.]+).*Safari/i,
  ];

  for (const pattern of patterns) {
    const match = ua.match(pattern);

    if (match && match[1]) {
      return match[1];
    }
  }

  return 'Unknown';
}

/* ============================================================
   MODEL FILE SIZE
   ============================================================ */

async function getModelFileSize(path) {
  try {
    const headResponse = await fetch(path, {
      method: 'HEAD',
      cache: 'force-cache',
    });

    const contentLength =
      headResponse.headers.get('content-length');

    if (contentLength) {
      const size = Number(contentLength);

      if (Number.isFinite(size) && size > 0) {
        return size;
      }
    }
  } catch (error) {
    console.warn(
      `HEAD request failed for ${path}`,
      error,
    );
  }

  try {
    const response = await fetch(path, {
      cache: 'force-cache',
    });

    if (!response.ok) {
      throw new Error(
        `HTTP ${response.status}`,
      );
    }

    const blob = await response.blob();

    return blob.size;
  } catch (error) {
    console.warn(
      `Unable to determine model size for ${path}`,
      error,
    );

    return null;
  }
}

/* ============================================================
   INPUT TENSOR
   ============================================================ */

function createInputTensor() {
  const totalValues =
    3 * INPUT_SIZE * INPUT_SIZE;

  const data =
    new Float32Array(totalValues);

  /*
   * Same input for every model.
   */
  data.fill(0.5);

  return new ort.Tensor(
    'float32',
    data,
    [1, 3, INPUT_SIZE, INPUT_SIZE],
  );
}

/* ============================================================
   STATISTICS
   ============================================================ */

function calculateStats(times) {
  const sorted = [...times].sort(
    (a, b) => a - b,
  );

  const average =
    times.reduce(
      (sum, value) => sum + value,
      0,
    ) / times.length;

  const median =
    sorted.length % 2 === 0
      ? (
          sorted[
            sorted.length / 2 - 1
          ] +
          sorted[
            sorted.length / 2
          ]
        ) / 2
      : sorted[
          Math.floor(
            sorted.length / 2,
          )
        ];

  const p95Index =
    Math.ceil(
      sorted.length * 0.95,
    ) - 1;

  const p95 =
    sorted[
      Math.max(0, p95Index)
    ];

  return {
    average,
    median,
    minimum: sorted[0],
    maximum:
      sorted[sorted.length - 1],
    p95,
    fps: 1000 / average,
  };
}

/* ============================================================
   RATING
   ============================================================ */

function getRating(ms) {
  if (ms < 30) {
    return 'Excellent';
  }

  if (ms < 50) {
    return 'Good';
  }

  if (ms < 100) {
    return 'Moderate';
  }

  if (ms < 200) {
    return 'Slow';
  }

  return 'Very Slow';
}

/* ============================================================
   BENCHMARK ONE MODEL
   ============================================================ */

async function benchmarkModel(model) {
  console.log('');
  console.log(
    '========================================',
  );
  console.log(
    `${model.name} START`,
  );
  console.log(
    '========================================',
  );

  /* ----------------------------------------------------------
     MODEL FILE SIZE
     ---------------------------------------------------------- */

  const modelSizeBytes =
    await getModelFileSize(
      model.path,
    );

  const modelSizeMB =
    modelSizeBytes !== null
      ? bytesToMB(modelSizeBytes)
      : null;

  console.log(
    `${model.name}: Model Size = ${
      modelSizeMB !== null
        ? `${modelSizeMB.toFixed(2)} MB`
        : 'Unavailable'
    }`,
  );

  /* ----------------------------------------------------------
     MEMORY BEFORE
     ---------------------------------------------------------- */

  tryGC();

  const memoryBefore =
    getMemoryInfo();

  console.log(
    `${model.name}: JS Heap Before = ${
      memoryBefore.usedMB !== null
        ? `${memoryBefore.usedMB.toFixed(2)} MB`
        : 'Unavailable'
    }`,
  );

  /* ----------------------------------------------------------
     CREATE SESSION
     ---------------------------------------------------------- */

  const session =
    await ort.InferenceSession.create(
      model.path,
      {
        executionProviders: [
          EXECUTION_PROVIDER,
        ],

        graphOptimizationLevel:
          'all',
      },
    );

  /* ----------------------------------------------------------
     MEMORY AFTER LOAD
     ---------------------------------------------------------- */

  const memoryAfterLoad =
    getMemoryInfo();

  console.log(
    `${model.name}: JS Heap After Load = ${
      memoryAfterLoad.usedMB !== null
        ? `${memoryAfterLoad.usedMB.toFixed(2)} MB`
        : 'Unavailable'
    }`,
  );

  /* ----------------------------------------------------------
     INPUT
     ---------------------------------------------------------- */

  const inputName =
    session.inputNames[0];

  if (!inputName) {
    await session.release();

    throw new Error(
      `${model.name}: Input name not found`,
    );
  }

  const inputTensor =
    createInputTensor();

  const feeds = {
    [inputName]: inputTensor,
  };

  /* ----------------------------------------------------------
     WARMUP
     ---------------------------------------------------------- */

  console.log(
    `${model.name}: Starting ${WARMUP_RUNS} warmup runs`,
  );

  for (
    let i = 0;
    i < WARMUP_RUNS;
    i++
  ) {
    await session.run(feeds);
  }

  /* ----------------------------------------------------------
     MEMORY AFTER WARMUP
     ---------------------------------------------------------- */

  const memoryAfterWarmup =
    getMemoryInfo();

  console.log(
    `${model.name}: JS Heap After Warmup = ${
      memoryAfterWarmup.usedMB !== null
        ? `${memoryAfterWarmup.usedMB.toFixed(2)} MB`
        : 'Unavailable'
    }`,
  );

  const ramUsedMB =
    memoryAfterWarmup.usedMB;

  /* ----------------------------------------------------------
     BENCHMARK
     ---------------------------------------------------------- */

  const times = [];

  console.log(
    `${model.name}: Starting ${BENCHMARK_RUNS} measured runs`,
  );

  for (
    let i = 0;
    i < BENCHMARK_RUNS;
    i++
  ) {
    /*
     * ONLY session.run() is measured.
     */

    const start =
      performance.now();

    await session.run(feeds);

    const end =
      performance.now();

    times.push(
      end - start,
    );
  }

  /* ----------------------------------------------------------
     STATISTICS
     ---------------------------------------------------------- */

  const stats =
    calculateStats(times);

  console.log(
    `${model.name}: Average = ${stats.average.toFixed(
      2,
    )} ms`,
  );

  console.log(
    `${model.name}: Median = ${stats.median.toFixed(
      2,
    )} ms`,
  );

  console.log(
    `${model.name}: P95 = ${stats.p95.toFixed(
      2,
    )} ms`,
  );

  console.log(
    `${model.name}: Min = ${stats.minimum.toFixed(
      2,
    )} ms`,
  );

  console.log(
    `${model.name}: Max = ${stats.maximum.toFixed(
      2,
    )} ms`,
  );

  console.log(
    `${model.name}: FPS = ${stats.fps.toFixed(
      2,
    )}`,
  );

  /* ----------------------------------------------------------
     FINAL MEMORY
     ---------------------------------------------------------- */

  const memoryAfterBenchmark =
    getMemoryInfo();

  console.log(
    `${model.name}: JS Heap After Benchmark = ${
      memoryAfterBenchmark.usedMB !== null
        ? `${memoryAfterBenchmark.usedMB.toFixed(2)} MB`
        : 'Unavailable'
    }`,
  );

  /* ----------------------------------------------------------
     RELEASE
     ---------------------------------------------------------- */

  await session.release();

  /* ----------------------------------------------------------
     RETURN
     ---------------------------------------------------------- */

  return {
    name: model.name,

    status: 'success',

    modelSizeBytes,

    modelSizeMB,

    ramUsedMB,

    ramBeforeMB:
      memoryBefore.usedMB,

    ramAfterLoadMB:
      memoryAfterLoad.usedMB,

    ramAfterWarmupMB:
      memoryAfterWarmup.usedMB,

    ramAfterBenchmarkMB:
      memoryAfterBenchmark.usedMB,

    ...stats,

    rating: getRating(
      stats.average,
    ),
  };
}

/* ============================================================
   HISTORY HELPERS
   ============================================================ */

function loadHistory() {
  try {
    const saved =
      localStorage.getItem(
        HISTORY_KEY,
      );

    if (!saved) {
      return [];
    }

    const parsed =
      JSON.parse(saved);

    return Array.isArray(parsed)
      ? parsed
      : [];
  } catch (error) {
    console.error(
      'Unable to load benchmark history',
      error,
    );

    return [];
  }
}

function saveHistory(history) {
  try {
    localStorage.setItem(
      HISTORY_KEY,
      JSON.stringify(history),
    );
  } catch (error) {
    console.error(
      'Unable to save benchmark history',
      error,
    );
  }
}

function getNextRunId(history) {
  let max = 0;

  history.forEach((run) => {
    const match =
      String(run.runId || '').match(
        /RUN-(\d+)/i,
      );

    if (match) {
      max = Math.max(
        max,
        Number(match[1]),
      );
    }
  });

  return `RUN-${String(
    max + 1,
  ).padStart(3, '0')}`;
}

/* ============================================================
   FORMAT HELPERS
   ============================================================ */

function formatNumber(value) {
  if (
    value === null ||
    value === undefined ||
    Number.isNaN(Number(value))
  ) {
    return 'N/A';
  }

  return Number(value).toFixed(2);
}

function formatMB(value) {
  if (
    value === null ||
    value === undefined ||
    Number.isNaN(Number(value))
  ) {
    return 'N/A';
  }

  return `${Number(value).toFixed(2)} MB`;
}

/* ============================================================
   APP
   ============================================================ */

export default function App() {
  const [yolo11Results, setYolo11Results] =
    useState([]);

  const [yolo26Results, setYolo26Results] =
    useState([]);

  const [running, setRunning] =
    useState(false);

  const [currentModel, setCurrentModel] =
    useState('');

  const [runningFamily, setRunningFamily] =
    useState('');

  const [error, setError] =
    useState('');

  const [yolo11Completed, setYolo11Completed] =
    useState(false);

  const [yolo26Completed, setYolo26Completed] =
    useState(false);

  const [history, setHistory] =
    useState([]);

  const [currentRunId, setCurrentRunId] =
    useState('');

  const [deviceName] =
    useState(() => detectDeviceName());

  const [browserName] =
    useState(() => detectBrowserName());

  const [browserVersion] =
    useState(() => detectBrowserVersion());

  const [osName] =
    useState(() => detectOS());

  /* ----------------------------------------------------------
     LOAD HISTORY
     ---------------------------------------------------------- */

  useEffect(() => {
    const savedHistory =
      loadHistory();

    setHistory(savedHistory);

    const nextId =
      getNextRunId(savedHistory);

    setCurrentRunId(nextId);
  }, []);

  /* ==========================================================
     START NEW RUN
     ========================================================== */

  function startNewRun() {
    const nextId =
      getNextRunId(history);

    setCurrentRunId(nextId);

    setYolo11Results([]);

    setYolo26Results([]);

    setYolo11Completed(false);

    setYolo26Completed(false);

    setError('');

    setCurrentModel('');

    setRunningFamily('');
  }

  /* ==========================================================
     TEST YOLO11
     ========================================================== */

  async function testYOLO11() {
    /*
     * Do not allow another run while benchmark is active.
     */
    if (running) {
      return;
    }

    /*
     * If the previous complete run is finished,
     * start a completely new run.
     */
    if (
      yolo11Completed &&
      yolo26Completed
    ) {
      startNewRun();
    }

    setRunning(true);

    setRunningFamily('YOLO11');

    setCurrentModel('');

    setError('');

    /*
     * Clear current run's YOLO11 results.
     */
    setYolo11Results([]);

    /*
     * If this is a fresh run, clear YOLO26 too.
     */
    if (
      yolo11Completed &&
      yolo26Completed
    ) {
      setYolo26Results([]);
    }

    const newResults = [];

    try {
      for (
        const model of YOLO11_MODELS
      ) {
        setCurrentModel(
          model.name,
        );

        try {
          const result =
            await benchmarkModel(
              model,
            );

          newResults.push(result);
        } catch (err) {
          console.error(
            `${model.name} failed`,
            err,
          );

          newResults.push({
            name: model.name,

            status: 'failed',

            error:
              err?.message ||
              String(err),
          });
        }

        /*
         * Show each model as soon as it finishes.
         */
        setYolo11Results([
          ...newResults,
        ]);
      }

      /*
       * YOLO11 is complete.
       * Now YOLO26 becomes available.
       */
      setYolo11Completed(true);
    } catch (err) {
      setError(
        err?.message ||
          String(err),
      );
    }

    setCurrentModel('');

    setRunningFamily('');

    setRunning(false);
  }

  /* ==========================================================
     TEST YOLO26
     ========================================================== */

  async function testYOLO26() {
    /*
     * Don't run while another benchmark is active.
     */
    if (running) {
      return;
    }

    /*
     * YOLO11 must finish first.
     */
    if (!yolo11Completed) {
      return;
    }

    /*
     * Prevent running YOLO26 twice in same run.
     */
    if (yolo26Completed) {
      return;
    }

    setRunning(true);

    setRunningFamily('YOLO26');

    setCurrentModel('');

    setError('');

    setYolo26Results([]);

    const newResults = [];

    try {
      for (
        const model of YOLO26_MODELS
      ) {
        setCurrentModel(
          model.name,
        );

        try {
          const result =
            await benchmarkModel(
              model,
            );

          newResults.push(result);
        } catch (err) {
          console.error(
            `${model.name} failed`,
            err,
          );

          newResults.push({
            name: model.name,

            status: 'failed',

            error:
              err?.message ||
              String(err),
          });
        }

        /*
         * Show each model immediately.
         */
        setYolo26Results([
          ...newResults,
        ]);
      }

      /*
       * YOLO26 complete.
       */
      setYolo26Completed(true);

      /*
       * Save COMPLETE RUN.
       *
       * Use local variables instead of React state
       * to avoid state timing problems.
       */
      const completedRun = {
        runId: currentRunId,

        timestamp:
          new Date().toISOString(),

        deviceName,

        browser: browserName,

        browserVersion,

        os: osName,

        runtime:
          'ONNX Runtime Web',

        executionProvider:
          EXECUTION_PROVIDER,

        inputSize:
          `${INPUT_SIZE} x ${INPUT_SIZE}`,

        warmupRuns:
          WARMUP_RUNS,

        benchmarkRuns:
          BENCHMARK_RUNS,

        yolo11Results:
          [...yolo11Results],

        yolo26Results:
          [...newResults],
      };

      const existingHistory =
        loadHistory();

      const updatedHistory = [
        ...existingHistory,
        completedRun,
      ];

      saveHistory(
        updatedHistory,
      );

      setHistory(
        updatedHistory,
      );

      /*
       * Prepare next Run ID.
       *
       * The current screen still shows this
       * completed run until user starts again.
       */
      setCurrentRunId(
        getNextRunId(
          updatedHistory,
        ),
      );
    } catch (err) {
      setError(
        err?.message ||
          String(err),
      );
    }

    setCurrentModel('');

    setRunningFamily('');

    setRunning(false);
  }

  /* ==========================================================
     FASTEST HELPERS
     ========================================================== */

  function getFastest(results) {
    const successful =
      results.filter(
        result =>
          result.status ===
          'success',
      );

    if (
      successful.length === 0
    ) {
      return null;
    }

    return successful.reduce(
      (best, current) =>
        current.average <
        best.average
          ? current
          : best,
    );
  }

  const fastestYOLO11 =
    getFastest(
      yolo11Results,
    );

  const fastestYOLO26 =
    getFastest(
      yolo26Results,
    );

  /* ==========================================================
     COMPARISON DATA
     ========================================================== */

  const comparison = [
    {
      size: 'Nano',

      yolo11:
        yolo11Results.find(
          result =>
            result.name ===
            'YOLO11n',
        ),

      yolo26:
        yolo26Results.find(
          result =>
            result.name ===
            'YOLO26n',
        ),
    },

    {
      size: 'Small',

      yolo11:
        yolo11Results.find(
          result =>
            result.name ===
            'YOLO11s',
        ),

      yolo26:
        yolo26Results.find(
          result =>
            result.name ===
            'YOLO26s',
        ),
    },

    {
      size: 'Medium',

      yolo11:
        yolo11Results.find(
          result =>
            result.name ===
            'YOLO11m',
        ),

      yolo26:
        yolo26Results.find(
          result =>
            result.name ===
            'YOLO26m',
        ),
    },

    {
      size: 'Large',

      yolo11:
        yolo11Results.find(
          result =>
            result.name ===
            'YOLO11l',
        ),

      yolo26:
        yolo26Results.find(
          result =>
            result.name ===
            'YOLO26l',
        ),
    },

    {
      size: 'X',

      yolo11:
        yolo11Results.find(
          result =>
            result.name ===
            'YOLO11x',
        ),

      yolo26:
        yolo26Results.find(
          result =>
            result.name ===
            'YOLO26x',
        ),
    },
  ];

  /* ==========================================================
     EXCEL EXPORT
     ========================================================== */

  function exportExcel() {
    try {
      const allHistory =
        loadHistory();

      if (
        !allHistory ||
        allHistory.length === 0
      ) {
        alert(
          'No completed benchmark runs available.',
        );

        return;
      }

      const workbook =
        XLSX.utils.book_new();

      /* ========================================================
         SHEET 1
         MAIN RESULTS

         Nano
           YOLO11
           YOLO26

         Small
           YOLO11
           YOLO26

         Medium
           YOLO11
           YOLO26

         Large
           YOLO11
           YOLO26

         X
           YOLO11
           YOLO26
         ======================================================== */

      const mainRows = [];

      /*
       * First title row.
       */
      mainRows.push([
        'YOLO11 vs YOLO26 WebGPU Benchmark',
      ]);

      mainRows.push([]);

      /*
       * Run information.
       */
      mainRows.push([
        'Model Size',
        'Model',
        'Run ID',
        'Device Name',
        'Browser',
        'OS',
        'File Size (MB)',
        'RAM Used (MB)',
        'Average (ms)',
        'Median (ms)',
        'P95 (ms)',
        'Min (ms)',
        'Max (ms)',
        'FPS',
        'Rating',
        'Timestamp',
      ]);

      const sizes = [
        {
          label: 'Nano',
          suffix: 'n',
        },
        {
          label: 'Small',
          suffix: 's',
        },
        {
          label: 'Medium',
          suffix: 'm',
        },
        {
          label: 'Large',
          suffix: 'l',
        },
        {
          label: 'X',
          suffix: 'x',
        },
      ];

      /*
       * Every run.
       *
       * Within every size:
       *
       * YOLO11
       * YOLO26
       */
      sizes.forEach(
        size => {
          allHistory.forEach(
            run => {
              const yolo11 =
                (
                  run.yolo11Results ||
                  []
                ).find(
                  result =>
                    result.name ===
                    `YOLO11${size.suffix}`,
                );

              const yolo26 =
                (
                  run.yolo26Results ||
                  []
                ).find(
                  result =>
                    result.name ===
                    `YOLO26${size.suffix}`,
                );

              if (yolo11) {
                mainRows.push([
                  size.label,

                  'YOLO11' +
                    size.suffix,

                  run.runId,

                  run.deviceName,

                  run.browser,

                  run.os,

                  yolo11.modelSizeMB !==
                  null
                    ? Number(
                        yolo11.modelSizeMB.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.ramUsedMB !==
                  null
                    ? Number(
                        yolo11.ramUsedMB.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.average !==
                  undefined
                    ? Number(
                        yolo11.average.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.median !==
                  undefined
                    ? Number(
                        yolo11.median.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.p95 !==
                  undefined
                    ? Number(
                        yolo11.p95.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.minimum !==
                  undefined
                    ? Number(
                        yolo11.minimum.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.maximum !==
                  undefined
                    ? Number(
                        yolo11.maximum.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.fps !==
                  undefined
                    ? Number(
                        yolo11.fps.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo11.rating,

                  run.timestamp,
                ]);
              }

              if (yolo26) {
                mainRows.push([
                  size.label,

                  'YOLO26' +
                    size.suffix,

                  run.runId,

                  run.deviceName,

                  run.browser,

                  run.os,

                  yolo26.modelSizeMB !==
                  null
                    ? Number(
                        yolo26.modelSizeMB.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.ramUsedMB !==
                  null
                    ? Number(
                        yolo26.ramUsedMB.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.average !==
                  undefined
                    ? Number(
                        yolo26.average.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.median !==
                  undefined
                    ? Number(
                        yolo26.median.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.p95 !==
                  undefined
                    ? Number(
                        yolo26.p95.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.minimum !==
                  undefined
                    ? Number(
                        yolo26.minimum.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.maximum !==
                  undefined
                    ? Number(
                        yolo26.maximum.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.fps !==
                  undefined
                    ? Number(
                        yolo26.fps.toFixed(
                          2,
                        ),
                      )
                    : 'N/A',

                  yolo26.rating,

                  run.timestamp,
                ]);
              }
            },
          );
        },
      );

      const wsMain =
        XLSX.utils.aoa_to_sheet(
          mainRows,
        );

      wsMain['!cols'] = [
        { wch: 14 },
        { wch: 16 },
        { wch: 12 },
        { wch: 22 },
        { wch: 20 },
        { wch: 14 },
        { wch: 16 },
        { wch: 17 },
        { wch: 16 },
        { wch: 16 },
        { wch: 14 },
        { wch: 14 },
        { wch: 14 },
        { wch: 12 },
        { wch: 16 },
        { wch: 25 },
      ];

      /*
       * Correct SheetJS merge syntax.
       *
       * DO NOT use:
       *
       * XLSX.utils.merge_cells()
       */
      wsMain['!merges'] = [
        {
          s: {
            r: 0,
            c: 0,
          },
          e: {
            r: 0,
            c: 15,
          },
        },
      ];

      XLSX.utils.book_append_sheet(
        workbook,
        wsMain,
        'Benchmark Results',
      );

      /* ========================================================
         SHEET 2
         EASY COMPARISON

         Nano:
           YOLO11 vs YOLO26

         Small:
           YOLO11 vs YOLO26

         etc.
         ======================================================== */

      const comparisonRows = [
        [
          'Model Size',
          'Run ID',
          'YOLO11 Average (ms)',
          'YOLO26 Average (ms)',
          'YOLO11 Median (ms)',
          'YOLO26 Median (ms)',
          'YOLO11 P95 (ms)',
          'YOLO26 P95 (ms)',
          'YOLO11 Min (ms)',
          'YOLO26 Min (ms)',
          'YOLO11 Max (ms)',
          'YOLO26 Max (ms)',
          'YOLO11 FPS',
          'YOLO26 FPS',
          'YOLO11 File Size (MB)',
          'YOLO26 File Size (MB)',
          'YOLO11 RAM (MB)',
          'YOLO26 RAM (MB)',
          'Faster Model',
          'Difference (ms)',
        ],
      ];

      allHistory.forEach(
        run => {
          sizes.forEach(
            size => {
              const yolo11 =
                (
                  run.yolo11Results ||
                  []
                ).find(
                  result =>
                    result.name ===
                    `YOLO11${size.suffix}`,
                );

              const yolo26 =
                (
                  run.yolo26Results ||
                  []
                ).find(
                  result =>
                    result.name ===
                    `YOLO26${size.suffix}`,
                );

              if (
                !yolo11 &&
                !yolo26
              ) {
                return;
              }

              let faster =
                'N/A';

              let difference =
                'N/A';

              if (
                yolo11 &&
                yolo26 &&
                typeof yolo11.average ===
                  'number' &&
                typeof yolo26.average ===
                  'number'
              ) {
                if (
                  yolo11.average <
                  yolo26.average
                ) {
                  faster =
                    'YOLO11';

                  difference =
                    Number(
                      (
                        yolo26.average -
                        yolo11.average
                      ).toFixed(2),
                    );
                } else if (
                  yolo26.average <
                  yolo11.average
                ) {
                  faster =
                    'YOLO26';

                  difference =
                    Number(
                      (
                        yolo11.average -
                        yolo26.average
                      ).toFixed(2),
                    );
                } else {
                  faster = 'Same';

                  difference = 0;
                }
              }

              comparisonRows.push([
                size.label,

                run.runId,

                yolo11?.average !==
                undefined
                  ? Number(
                      yolo11.average.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.average !==
                undefined
                  ? Number(
                      yolo26.average.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.median !==
                undefined
                  ? Number(
                      yolo11.median.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.median !==
                undefined
                  ? Number(
                      yolo26.median.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.p95 !==
                undefined
                  ? Number(
                      yolo11.p95.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.p95 !==
                undefined
                  ? Number(
                      yolo26.p95.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.minimum !==
                undefined
                  ? Number(
                      yolo11.minimum.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.minimum !==
                undefined
                  ? Number(
                      yolo26.minimum.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.maximum !==
                undefined
                  ? Number(
                      yolo11.maximum.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.maximum !==
                undefined
                  ? Number(
                      yolo26.maximum.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.fps !==
                undefined
                  ? Number(
                      yolo11.fps.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.fps !==
                undefined
                  ? Number(
                      yolo26.fps.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.modelSizeMB !==
                null &&
                yolo11?.modelSizeMB !==
                  undefined
                  ? Number(
                      yolo11.modelSizeMB.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.modelSizeMB !==
                null &&
                yolo26?.modelSizeMB !==
                  undefined
                  ? Number(
                      yolo26.modelSizeMB.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo11?.ramUsedMB !==
                null &&
                yolo11?.ramUsedMB !==
                  undefined
                  ? Number(
                      yolo11.ramUsedMB.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                yolo26?.ramUsedMB !==
                null &&
                yolo26?.ramUsedMB !==
                  undefined
                  ? Number(
                      yolo26.ramUsedMB.toFixed(
                        2,
                      ),
                    )
                  : 'N/A',

                faster,

                difference,
              ]);
            },
          );
        },
      );

      const wsComparison =
        XLSX.utils.aoa_to_sheet(
          comparisonRows,
        );

      wsComparison['!cols'] = [
        { wch: 14 },
        { wch: 12 },
        { wch: 20 },
        { wch: 20 },
        { wch: 20 },
        { wch: 20 },
        { wch: 18 },
        { wch: 18 },
        { wch: 18 },
        { wch: 18 },
        { wch: 18 },
        { wch: 18 },
        { wch: 15 },
        { wch: 15 },
        { wch: 21 },
        { wch: 21 },
        { wch: 18 },
        { wch: 18 },
        { wch: 16 },
        { wch: 18 },
      ];

      XLSX.utils.book_append_sheet(
        workbook,
        wsComparison,
        'YOLO11 vs YOLO26',
      );

      /* ========================================================
         SHEET 3
         RUN SUMMARY
         ======================================================== */

      const summaryRows = [
        [
          'Run ID',
          'Timestamp',
          'Device',
          'Browser',
          'OS',
          'YOLO11 Fastest',
          'YOLO11 Avg (ms)',
          'YOLO11 FPS',
          'YOLO26 Fastest',
          'YOLO26 Avg (ms)',
          'YOLO26 FPS',
          'Overall Winner',
        ],
      ];

      allHistory.forEach(
        run => {
          const fastest11 =
            getFastest(
              run.yolo11Results ||
                [],
            );

          const fastest26 =
            getFastest(
              run.yolo26Results ||
                [],
            );

          let overallWinner =
            'N/A';

          if (
            fastest11 &&
            fastest26
          ) {
            if (
              fastest11.average <
              fastest26.average
            ) {
              overallWinner =
                'YOLO11';
            } else if (
              fastest26.average <
              fastest11.average
            ) {
              overallWinner =
                'YOLO26';
            } else {
              overallWinner =
                'Same';
            }
          }

          summaryRows.push([
            run.runId,

            run.timestamp,

            run.deviceName,

            run.browser,

            run.os,

            fastest11?.name ||
              'N/A',

            fastest11
              ? Number(
                  fastest11.average.toFixed(
                    2,
                  ),
                )
              : 'N/A',

            fastest11
              ? Number(
                  fastest11.fps.toFixed(
                    2,
                  ),
                )
              : 'N/A',

            fastest26?.name ||
              'N/A',

            fastest26
              ? Number(
                  fastest26.average.toFixed(
                    2,
                  ),
                )
              : 'N/A',

            fastest26
              ? Number(
                  fastest26.fps.toFixed(
                    2,
                  ),
                )
              : 'N/A',

            overallWinner,
          ]);
        },
      );

      const wsSummary =
        XLSX.utils.aoa_to_sheet(
          summaryRows,
        );

      wsSummary['!cols'] = [
        { wch: 12 },
        { wch: 25 },
        { wch: 20 },
        { wch: 20 },
        { wch: 14 },
        { wch: 18 },
        { wch: 18 },
        { wch: 15 },
        { wch: 18 },
        { wch: 18 },
        { wch: 15 },
        { wch: 16 },
      ];

      XLSX.utils.book_append_sheet(
        workbook,
        wsSummary,
        'Run Summary',
      );

      /* ========================================================
         SHEET 4
         SYSTEM INFORMATION
         ======================================================== */

      const systemRows = [
        [
          'Run ID',
          'Timestamp',
          'Device Name',
          'Browser',
          'Browser Version',
          'OS',
          'Runtime',
          'Execution Provider',
          'Input Size',
          'Warmup Runs',
          'Benchmark Runs',
        ],
      ];

      allHistory.forEach(
        run => {
          systemRows.push([
            run.runId,

            run.timestamp,

            run.deviceName,

            run.browser,

            run.browserVersion,

            run.os,

            run.runtime,

            run.executionProvider,

            run.inputSize,

            run.warmupRuns,

            run.benchmarkRuns,
          ]);
        },
      );

      const wsSystem =
        XLSX.utils.aoa_to_sheet(
          systemRows,
        );

      wsSystem['!cols'] = [
        { wch: 12 },
        { wch: 25 },
        { wch: 22 },
        { wch: 20 },
        { wch: 18 },
        { wch: 14 },
        { wch: 20 },
        { wch: 20 },
        { wch: 15 },
        { wch: 14 },
        { wch: 16 },
      ];

      XLSX.utils.book_append_sheet(
        workbook,
        wsSystem,
        'System Info',
      );

      /* ========================================================
         FILE NAME
         ======================================================== */

      const safeDeviceName =
        String(
          deviceName ||
            'Device',
        )
          .replace(
            /[^a-zA-Z0-9-_ ]/g,
            '',
          )
          .replace(
            /\s+/g,
            '_',
          );

      const date =
        new Date()
          .toISOString()
          .replace(
            /[:.]/g,
            '-',
          );

      const filename =
        `YOLO11_vs_YOLO26_Benchmark_${safeDeviceName}_${date}.xlsx`;

      XLSX.writeFile(
        workbook,
        filename,
      );

      console.log(
        'Excel exported:',
        filename,
      );
    } catch (err) {
      console.error(
        'Excel export failed:',
        err,
      );

      alert(
        `Excel export failed:\n${err.message}`,
      );
    }
  }

  /* ==========================================================
     CLEAR HISTORY
     ========================================================== */

  function clearHistory() {
    const confirmed =
      window.confirm(
        'Are you sure you want to delete all benchmark history?',
      );

    if (!confirmed) {
      return;
    }

    localStorage.removeItem(
      HISTORY_KEY,
    );

    setHistory([]);

    /*
     * Reset current run.
     */
    setYolo11Results([]);

    setYolo26Results([]);

    setYolo11Completed(false);

    setYolo26Completed(false);

    setCurrentRunId(
      'RUN-001',
    );

    setError('');
  }

  /* ==========================================================
     BUTTON STATES
     ========================================================== */

  /*
   * YOLO11:
   *
   * - Disabled while running.
   * - Disabled after YOLO11 until YOLO26 completes.
   * - Enabled again after complete full run.
   */
  const disableYOLO11 =
    running ||
    (
      yolo11Completed &&
      !yolo26Completed
    );

  /*
   * YOLO26:
   *
   * - Disabled while running.
   * - Disabled until YOLO11 completes.
   * - Disabled after YOLO26 completes.
   * - Enabled after YOLO11 completes.
   */
  const disableYOLO26 =
    running ||
    !yolo11Completed ||
    yolo26Completed;

  /* ==========================================================
     RENDER
     ========================================================== */

  return (
    <div className="app">
      <div className="container">

        {/* ====================================================
            HEADER
            ==================================================== */}

        <h1>
          YOLO11 vs YOLO26 WebGPU Benchmark
        </h1>

        <p className="subtitle">
          ONNX Runtime Web — Local Browser GPU Inference
        </p>

        {/* ====================================================
            BENCHMARK INFORMATION
            ==================================================== */}

        <div className="info">

          <div>
            <strong>
              Runtime
            </strong>

            <span>
              ONNX Runtime Web
            </span>
          </div>

          <div>
            <strong>
              Execution
            </strong>

            <span>
              WebGPU
            </span>
          </div>

          <div>
            <strong>
              Input
            </strong>

            <span>
              640 × 640
            </span>
          </div>

          <div>
            <strong>
              Warmup
            </strong>

            <span>
              {WARMUP_RUNS}
            </span>
          </div>

          <div>
            <strong>
              Runs
            </strong>

            <span>
              {BENCHMARK_RUNS}
            </span>
          </div>

          <div>
            <strong>
              RAM
            </strong>

            <span>
              JS Heap
            </span>
          </div>

        </div>

        {/* ====================================================
            DEVICE INFORMATION
            ==================================================== */}

        <div
          style={{
            marginTop: '15px',
            padding: '15px 20px',
            background: '#ffffff',
            borderRadius: '12px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '20px',
            flexWrap: 'wrap',
            boxShadow:
              '0 2px 8px rgba(0,0,0,0.04)',
          }}
        >

          <div>
            <strong>
              Device
            </strong>

            <div
              style={{
                marginTop: '5px',
              }}
            >
              {deviceName}
            </div>
          </div>

          <div>
            <strong>
              Browser
            </strong>

            <div
              style={{
                marginTop: '5px',
              }}
            >
              {browserName}
            </div>
          </div>

          <div>
            <strong>
              OS
            </strong>

            <div
              style={{
                marginTop: '5px',
              }}
            >
              {osName}
            </div>
          </div>

          <div>
            <strong>
              Current Run
            </strong>

            <div
              style={{
                marginTop: '5px',
              }}
            >
              {currentRunId}
            </div>
          </div>

        </div>

        {/* ====================================================
            CONTROLS
            ==================================================== */}

        <div className="controls">

          <div className="provider">

            <strong>
              Execution Provider
            </strong>

            <span>
              WebGPU
            </span>

          </div>

          <div
            style={{
              display: 'flex',
              gap: '10px',
              flexWrap: 'wrap',
            }}
          >

            {/* YOLO11 BUTTON */}

            <button
              onClick={
                testYOLO11
              }
              disabled={
                disableYOLO11
              }
            >
              {runningFamily ===
              'YOLO11'
                ? `Testing ${currentModel}...`
                : yolo11Completed &&
                  yolo26Completed
                ? 'Test YOLO11 Models — New Run'
                : 'Test YOLO11 Models'}
            </button>

            {/* YOLO26 BUTTON */}

            <button
              onClick={
                testYOLO26
              }
              disabled={
                disableYOLO26
              }
            >
              {runningFamily ===
              'YOLO26'
                ? `Testing ${currentModel}...`
                : yolo26Completed
                ? 'YOLO26 Completed'
                : !yolo11Completed
                ? 'Run YOLO11 First'
                : 'Test YOLO26 Models'}
            </button>

            {/* EXPORT */}

            <button
              onClick={
                exportExcel
              }
              disabled={
                history.length === 0
              }
            >
              Export Excel
            </button>

            {/* CLEAR */}

            <button
              onClick={
                clearHistory
              }
              disabled={
                history.length === 0
              }
            >
              Clear History
            </button>

          </div>

        </div>

        {/* ====================================================
            ERROR
            ==================================================== */}

        {error && (
          <div className="error">
            {error}
          </div>
        )}

        {/* ====================================================
            CURRENT RUN
            ==================================================== */}

        <div
          style={{
            textAlign: 'center',
            margin:
              '20px 0 10px',
            fontWeight: '600',
          }}
        >
          Current Run: {currentRunId}
        </div>

        {/* ====================================================
            YOLO11 RESULTS
            ==================================================== */}

        <div className="results">

          <h2>
            YOLO11 Benchmark Results
          </h2>

          {yolo11Results.length ===
          0 ? (
            <p>
              Click "Test YOLO11 Models"
              to start the YOLO11 benchmark.
            </p>
          ) : (
            <div className="tableWrapper">

              <table>

                <thead>

                  <tr>

                    <th>
                      Model
                    </th>

                    <th>
                      Status
                    </th>

                    <th>
                      File Size
                    </th>

                    <th>
                      RAM Used
                    </th>

                    <th>
                      Average
                    </th>

                    <th>
                      Median
                    </th>

                    <th>
                      P95
                    </th>

                    <th>
                      Min
                    </th>

                    <th>
                      Max
                    </th>

                    <th>
                      FPS
                    </th>

                    <th>
                      Rating
                    </th>

                  </tr>

                </thead>

                <tbody>

                  {yolo11Results.map(
                    result => (

                      <tr
                        key={
                          result.name
                        }
                      >

                        <td>
                          <strong>
                            {
                              result.name
                            }
                          </strong>
                        </td>

                        {result.status ===
                        'success' ? (
                          <>

                            <td className="success">
                              RUNS
                            </td>

                            <td>
                              {formatMB(
                                result.modelSizeMB,
                              )}
                            </td>

                            <td>
                              {formatMB(
                                result.ramUsedMB,
                              )}
                            </td>

                            <td>
                              {formatNumber(
                                result.average,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.median,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.p95,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.minimum,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.maximum,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.fps,
                              )}
                            </td>

                            <td>
                              {
                                result.rating
                              }
                            </td>

                          </>
                        ) : (

                          <td
                            colSpan="10"
                            className="failed"
                          >
                            FAILED

                            <div className="errorSmall">
                              {
                                result.error
                              }
                            </div>
                          </td>

                        )}

                      </tr>

                    ),
                  )}

                </tbody>

              </table>

            </div>
          )}

        </div>

        {/* ====================================================
            YOLO11 FASTEST
            ==================================================== */}

        {fastestYOLO11 && (

          <div className="fastest">

            <h2>
              Fastest YOLO11
            </h2>

            <div className="fastestModel">
              {
                fastestYOLO11.name
              }
            </div>

            <div className="fastestTime">
              {formatNumber(
                fastestYOLO11.average,
              )}{' '}
              ms
            </div>

            <div>
              {formatNumber(
                fastestYOLO11.fps,
              )}{' '}
              FPS
            </div>

          </div>

        )}

        {/* ====================================================
            YOLO26 RESULTS
            ==================================================== */}

        <div className="results">

          <h2>
            YOLO26 Benchmark Results
          </h2>

          {yolo26Results.length ===
          0 ? (
            <p>
              {yolo11Completed
                ? 'Click "Test YOLO26 Models" to start the YOLO26 benchmark.'
                : 'Complete the YOLO11 benchmark first.'}
            </p>
          ) : (

            <div className="tableWrapper">

              <table>

                <thead>

                  <tr>

                    <th>
                      Model
                    </th>

                    <th>
                      Status
                    </th>

                    <th>
                      File Size
                    </th>

                    <th>
                      RAM Used
                    </th>

                    <th>
                      Average
                    </th>

                    <th>
                      Median
                    </th>

                    <th>
                      P95
                    </th>

                    <th>
                      Min
                    </th>

                    <th>
                      Max
                    </th>

                    <th>
                      FPS
                    </th>

                    <th>
                      Rating
                    </th>

                  </tr>

                </thead>

                <tbody>

                  {yolo26Results.map(
                    result => (

                      <tr
                        key={
                          result.name
                        }
                      >

                        <td>
                          <strong>
                            {
                              result.name
                            }
                          </strong>
                        </td>

                        {result.status ===
                        'success' ? (
                          <>

                            <td className="success">
                              RUNS
                            </td>

                            <td>
                              {formatMB(
                                result.modelSizeMB,
                              )}
                            </td>

                            <td>
                              {formatMB(
                                result.ramUsedMB,
                              )}
                            </td>

                            <td>
                              {formatNumber(
                                result.average,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.median,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.p95,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.minimum,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.maximum,
                              )}{' '}
                              ms
                            </td>

                            <td>
                              {formatNumber(
                                result.fps,
                              )}
                            </td>

                            <td>
                              {
                                result.rating
                              }
                            </td>

                          </>
                        ) : (

                          <td
                            colSpan="10"
                            className="failed"
                          >
                            FAILED

                            <div className="errorSmall">
                              {
                                result.error
                              }
                            </div>
                          </td>

                        )}

                      </tr>

                    ),
                  )}

                </tbody>

              </table>

            </div>

          )}

        </div>

        {/* ====================================================
            YOLO26 FASTEST
            ==================================================== */}

        {fastestYOLO26 && (

          <div className="fastest">

            <h2>
              Fastest YOLO26
            </h2>

            <div className="fastestModel">
              {
                fastestYOLO26.name
              }
            </div>

            <div className="fastestTime">
              {formatNumber(
                fastestYOLO26.average,
              )}{' '}
              ms
            </div>

            <div>
              {formatNumber(
                fastestYOLO26.fps,
              )}{' '}
              FPS
            </div>

          </div>

        )}

        {/* ====================================================
            FINAL COMPARISON
            ==================================================== */}

        <div className="results">

          <h2>
            YOLO11 vs YOLO26 Comparison
          </h2>

          <div className="tableWrapper">

            <table>

              <thead>

                <tr>

                  <th>
                    Model Size
                  </th>

                  <th>
                    YOLO11
                  </th>

                  <th>
                    YOLO26
                  </th>

                  <th>
                    YOLO11 FPS
                  </th>

                  <th>
                    YOLO26 FPS
                  </th>

                  <th>
                    Faster Model
                  </th>

                  <th>
                    Difference
                  </th>

                </tr>

              </thead>

              <tbody>

                {comparison.map(
                  row => {

                    const yolo11Ready =
                      row.yolo11 &&
                      row.yolo11.status ===
                        'success';

                    const yolo26Ready =
                      row.yolo26 &&
                      row.yolo26.status ===
                        'success';

                    let faster =
                      '—';

                    let difference =
                      '—';

                    if (
                      yolo11Ready &&
                      yolo26Ready
                    ) {

                      if (
                        row.yolo11.average <
                        row.yolo26.average
                      ) {

                        faster =
                          'YOLO11';

                        difference =
                          `${(
                            row.yolo26.average -
                            row.yolo11.average
                          ).toFixed(
                            2,
                          )} ms`;

                      } else if (
                        row.yolo26.average <
                        row.yolo11.average
                      ) {

                        faster =
                          'YOLO26';

                        difference =
                          `${(
                            row.yolo11.average -
                            row.yolo26.average
                          ).toFixed(
                            2,
                          )} ms`;

                      } else {

                        faster =
                          'Same';

                        difference =
                          '0.00 ms';

                      }
                    }

                    return (

                      <tr
                        key={
                          row.size
                        }
                      >

                        <td>
                          <strong>
                            {
                              row.size
                            }
                          </strong>
                        </td>

                        <td>
                          {yolo11Ready
                            ? `${formatNumber(
                                row.yolo11.average,
                              )} ms`
                            : '—'}
                        </td>

                        <td>
                          {yolo26Ready
                            ? `${formatNumber(
                                row.yolo26.average,
                              )} ms`
                            : '—'}
                        </td>

                        <td>
                          {yolo11Ready
                            ? formatNumber(
                                row.yolo11.fps,
                              )
                            : '—'}
                        </td>

                        <td>
                          {yolo26Ready
                            ? formatNumber(
                                row.yolo26.fps,
                              )
                            : '—'}
                        </td>

                        <td>
                          <strong>
                            {
                              faster
                            }
                          </strong>
                        </td>

                        <td>
                          {
                            difference
                          }
                        </td>

                      </tr>

                    );
                  },
                )}

              </tbody>

            </table>

          </div>

        </div>

        {/* ====================================================
            HISTORY
            ==================================================== */}

        {history.length > 0 && (

          <div className="results">

            <h2>
              Completed Benchmark Runs
            </h2>

            <div className="tableWrapper">

              <table>

                <thead>

                  <tr>

                    <th>
                      Run
                    </th>

                    <th>
                      Device
                    </th>

                    <th>
                      Browser
                    </th>

                    <th>
                      OS
                    </th>

                    <th>
                      Date / Time
                    </th>

                    <th>
                      YOLO11
                    </th>

                    <th>
                      YOLO26
                    </th>

                  </tr>

                </thead>

                <tbody>

                  {history
                    .slice()
                    .reverse()
                    .map(
                      run => (

                        <tr
                          key={
                            run.runId +
                            run.timestamp
                          }
                        >

                          <td>
                            <strong>
                              {
                                run.runId
                              }
                            </strong>
                          </td>

                          <td>
                            {
                              run.deviceName
                            }
                          </td>

                          <td>
                            {
                              run.browser
                            }
                          </td>

                          <td>
                            {
                              run.os
                            }
                          </td>

                          <td>
                            {new Date(
                              run.timestamp,
                            ).toLocaleString()}
                          </td>

                          <td className="success">
                            {
                              (
                                run.yolo11Results ||
                                []
                              ).length
                            } / 5
                          </td>

                          <td className="success">
                            {
                              (
                                run.yolo26Results ||
                                []
                              ).length
                            } / 5
                          </td>

                        </tr>

                      ),
                    )}

                </tbody>

              </table>

            </div>

          </div>

        )}

        {/* ====================================================
            IMPORTANT INFORMATION
            ==================================================== */}

        <div className="important">

          <h3>
            Benchmark Information
          </h3>

          <p>
            YOLO11 and YOLO26 are
            benchmarked separately using
            the same methodology.
          </p>

          <p>
            Each model uses WebGPU with
            a {INPUT_SIZE} ×{' '}
            {INPUT_SIZE} input.
          </p>

          <p>
            Each model performs{' '}
            {WARMUP_RUNS} warmup runs
            followed by{' '}
            {BENCHMARK_RUNS} measured
            inference runs.
          </p>

          <p>
            Only{' '}
            <strong>
              session.run()
            </strong>{' '}
            is included in the measured
            inference time.
          </p>

          <p>
            <strong>
              File Size
            </strong>{' '}
            represents the actual ONNX
            model file size.
          </p>

          <p>
            <strong>
              RAM Used
            </strong>{' '}
            represents browser JavaScript
            heap usage after model warmup.
            It is not GPU VRAM.
          </p>

          <p>
            <strong>
              FPS
            </strong>{' '}
            is calculated as:
          </p>

          <p>
            <code>
              FPS = 1000 / Average Inference Time
            </code>
          </p>

          <p>
            The final comparison compares
            models of the same size:
            Nano vs Nano, Small vs Small,
            Medium vs Medium, Large vs
            Large, and X vs X.
          </p>

          <p>
            Completed runs are stored
            locally in the browser so
            multiple benchmark runs are
            not overwritten.
          </p>

        </div>

      </div>
    </div>
  );
}