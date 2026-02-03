export type Offer =
  | { type: "percent"; value: number }
  | { type: "amount"; value: number }
  | { type: "unknown" };

export type ExtractionItem = {
  productName: string;
  description?: string;
  price?: number;
  offer?: Offer;
  limit?: string;
  quantity?: string;
  confidence: number;
};

export type ExtractionResult = {
  campaignId: string;
  pageNumber: number;
  items: ExtractionItem[];
};

type PageResult = ExtractionResult & { error?: string };

export type AirtableProduct = {
  id: string;
  sku?: string;
  productName: string;
  description?: string;
  price?: number;
  offer?: Offer;
  limit?: string;
  quantity?: string;
};

export type ValidationFinding = {
  status: "exact" | "mismatch" | "missing" | "ambiguous" | "low_confidence";
  extracted: ExtractionItem;
  matchedId?: string;
  mismatches?: string[];
};

export type PageValidation = {
  campaignId: string;
  pageNumber: number;
  findings: ValidationFinding[];
  errors: string[];
};

export type ValidationReport = {
  campaignId: string;
  pages: PageValidation[];
  summary: {
    totalPages: number;
    totalItems: number;
    exactMatches: number;
    mismatches: number;
    missing: number;
    ambiguous: number;
    lowConfidence: number;
    failedPages: number;
  };
};

export type PageTask = {
  campaignId: string;
  pageNumber: number;
  pageImageUrl: string;
};

export type ExtractionService = {
  extractPage(task: PageTask): Promise<ExtractionResult>;
};

export type AirtableService = {
  fetchCampaignProducts(campaignId: string): Promise<AirtableProduct[]>;
};

export type Logger = {
  info(message: string, meta?: Record<string, unknown>): void;
  warn(message: string, meta?: Record<string, unknown>): void;
  error(message: string, meta?: Record<string, unknown>): void;
};

export type PipelineOptions = {
  concurrency: number;
  maxRetries: number;
  minConfidence: number;
  logger: Logger;
};

const defaultLogger: Logger = {
  info: () => undefined,
  warn: () => undefined,
  error: () => undefined,
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const backoff = (attempt: number) => Math.min(5000, 300 * 2 ** attempt);

async function withRetry<T>(
  task: () => Promise<T>,
  maxRetries: number,
  logger: Logger,
  context: Record<string, unknown>,
): Promise<T> {
  let attempt = 0;
  // eslint-disable-next-line no-constant-condition
  while (true) {
    try {
      return await task();
    } catch (error) {
      attempt += 1;
      logger.warn("Task attempt failed", {
        ...context,
        attempt,
        error: error instanceof Error ? error.message : String(error),
      });
      if (attempt > maxRetries) {
        throw error;
      }
      await sleep(backoff(attempt));
    }
  }
}

class WorkerPool<TTask, TResult> {
  private tasks: TTask[];
  private readonly concurrency: number;
  private readonly worker: (task: TTask) => Promise<TResult>;

  constructor(
    tasks: TTask[],
    worker: (task: TTask) => Promise<TResult>,
    concurrency: number,
  ) {
    this.tasks = tasks;
    this.worker = worker;
    this.concurrency = Math.max(1, concurrency);
  }

  async runAll(): Promise<TResult[]> {
    const results: TResult[] = [];
    const workers = Array.from({ length: this.concurrency }, async () => {
      while (this.tasks.length > 0) {
        const task = this.tasks.shift();
        if (!task) {
          return;
        }
        const result = await this.worker(task);
        results.push(result);
      }
    });
    await Promise.all(workers);
    return results;
  }
}

const normalizeToken = (value: string) =>
  value
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(" ")
    .filter(Boolean);

const tokenSimilarity = (a: string, b: string) => {
  const aTokens = new Set(normalizeToken(a));
  const bTokens = new Set(normalizeToken(b));
  const intersection = [...aTokens].filter((token) => bTokens.has(token));
  const union = new Set([...aTokens, ...bTokens]);
  return union.size === 0 ? 0 : intersection.length / union.size;
};

const offersEqual = (left?: Offer, right?: Offer) => {
  if (!left || !right) {
    return false;
  }
  if (left.type !== right.type) {
    return false;
  }
  if (left.type === "unknown" || right.type === "unknown") {
    return true;
  }
  return left.value === right.value;
};

const priceMatches = (left?: number, right?: number) => {
  if (left === undefined || right === undefined) {
    return false;
  }
  return Math.abs(left - right) < 0.01;
};

const matchItem = (
  item: ExtractionItem,
  products: AirtableProduct[],
): { match?: AirtableProduct; ambiguous: boolean } => {
  const scored = products
    .map((product) => ({
      product,
      score: tokenSimilarity(item.productName, product.productName),
    }))
    .filter((entry) => entry.score > 0.35)
    .sort((a, b) => b.score - a.score);

  if (scored.length === 0) {
    return { ambiguous: false };
  }

  if (scored.length > 1 && scored[0].score - scored[1].score < 0.1) {
    return { ambiguous: true };
  }

  return { match: scored[0].product, ambiguous: false };
};

export async function runCampaignValidation(
  tasks: PageTask[],
  extractionService: ExtractionService,
  airtableService: AirtableService,
  options: Partial<PipelineOptions> = {},
): Promise<ValidationReport> {
  const {
    concurrency = 8,
    maxRetries = 2,
    minConfidence = 0.7,
    logger = defaultLogger,
  } = options;

  if (tasks.length === 0) {
    return {
      campaignId: "",
      pages: [],
      summary: {
        totalPages: 0,
        totalItems: 0,
        exactMatches: 0,
        mismatches: 0,
        missing: 0,
        ambiguous: 0,
        lowConfidence: 0,
        failedPages: 0,
      },
    };
  }

  const campaignId = tasks[0].campaignId;
  const products = await airtableService.fetchCampaignProducts(campaignId);

  const pageResults = await new WorkerPool(
    [...tasks],
    async (task) => {
      logger.info("Processing page", { pageNumber: task.pageNumber });
      try {
        const result = await withRetry(
          () => extractionService.extractPage(task),
          maxRetries,
          logger,
          { pageNumber: task.pageNumber },
        );
        return result;
      } catch (error) {
        const errorMessage = error instanceof Error ? error.message : String(error);
        logger.error("Page processing failed", {
          pageNumber: task.pageNumber,
          error: errorMessage,
        });
        return {
          campaignId: task.campaignId,
          pageNumber: task.pageNumber,
          items: [],
          error: errorMessage,
        };
      }
    },
    concurrency,
  ).runAll() as Promise<PageResult[]>;

  const pages: PageValidation[] = pageResults.map((result) => {
    const errors: string[] = result.error ? [result.error] : [];
    const findings = result.items.map((item) => {
      if (item.confidence < minConfidence) {
        return {
          status: "low_confidence" as const,
          extracted: item,
        };
      }

      const match = matchItem(item, products);
      if (match.ambiguous) {
        return {
          status: "ambiguous" as const,
          extracted: item,
        };
      }

      if (!match.match) {
        return {
          status: "missing" as const,
          extracted: item,
        };
      }

      const mismatches: string[] = [];
      if (!priceMatches(item.price, match.match.price)) {
        mismatches.push("price");
      }
      if (item.offer && !offersEqual(item.offer, match.match.offer)) {
        mismatches.push("offer");
      }
      if (item.quantity && item.quantity !== match.match.quantity) {
        mismatches.push("quantity");
      }
      if (item.limit && item.limit !== match.match.limit) {
        mismatches.push("limit");
      }

      if (mismatches.length > 0) {
        return {
          status: "mismatch" as const,
          extracted: item,
          matchedId: match.match.id,
          mismatches,
        };
      }

      return {
        status: "exact" as const,
        extracted: item,
        matchedId: match.match.id,
      };
    });

    return {
      campaignId: result.campaignId,
      pageNumber: result.pageNumber,
      findings,
      errors,
    };
  });

  const summary = pages.reduce(
    (acc, page) => {
      acc.totalPages += 1;
      acc.totalItems += page.findings.length;
      if (page.errors.length > 0) {
        acc.failedPages += 1;
      }
      for (const finding of page.findings) {
        if (finding.status === "exact") acc.exactMatches += 1;
        if (finding.status === "mismatch") acc.mismatches += 1;
        if (finding.status === "missing") acc.missing += 1;
        if (finding.status === "ambiguous") acc.ambiguous += 1;
        if (finding.status === "low_confidence") acc.lowConfidence += 1;
      }
      return acc;
    },
    {
      totalPages: 0,
      totalItems: 0,
      exactMatches: 0,
      mismatches: 0,
      missing: 0,
      ambiguous: 0,
      lowConfidence: 0,
      failedPages: 0,
    },
  );

  return {
    campaignId,
    pages,
    summary,
  };
}
