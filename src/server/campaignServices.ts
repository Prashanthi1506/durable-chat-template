import type {
  AirtableProduct,
  AirtableService,
  ExtractionItem,
  ExtractionResult,
  ExtractionService,
  Offer,
  PageTask,
} from "./campaignPipeline";
import { runCampaignValidation, type PipelineOptions } from "./campaignPipeline";

export type VisionModelConfig = {
  endpoint: string;
  apiKey: string;
  model: string;
  timeoutMs?: number;
};

export type AirtableConfig = {
  apiKey: string;
  baseId: string;
  tableName: string;
  view?: string;
  fieldMap: {
    productName: string;
    description?: string;
    price?: string;
    offer?: string;
    limit?: string;
    quantity?: string;
    sku?: string;
  };
};

export type PdfRenderConfig = {
  endpoint: string;
  apiKey?: string;
  timeoutMs?: number;
};

export type ImageCropConfig = {
  endpoint: string;
  apiKey?: string;
  timeoutMs?: number;
};

export type HybridVisionConfig = VisionModelConfig & {
  cropper?: ImageCropConfig;
  maxTilesPerPage?: number;
};

type VisionResponseShape = {
  items?: Array<{
    productName?: string;
    description?: string;
    price?: number | string;
    offer?: Offer | string | null;
    limit?: string;
    quantity?: string;
    confidence?: number;
    bbox?: [number, number, number, number];
  }>;
};

type LayoutDetectionResponse = {
  tiles?: Array<{
    bbox: [number, number, number, number];
    label?: string;
  }>;
};

const defaultTimeoutMs = 20000;

const normalizeOffer = (offer?: Offer | string | null): Offer | undefined => {
  if (!offer) {
    return undefined;
  }
  if (typeof offer !== "string") {
    return offer;
  }
  const percentMatch = offer.match(/(\d+(?:\.\d+)?)\s*%/i);
  if (percentMatch) {
    return { type: "percent", value: Number(percentMatch[1]) };
  }
  const amountMatch = offer.match(/\$\s*(\d+(?:\.\d+)?)/i);
  if (amountMatch) {
    return { type: "amount", value: Number(amountMatch[1]) };
  }
  return { type: "unknown" };
};

const normalizePrice = (price?: number | string): number | undefined => {
  if (price === undefined) {
    return undefined;
  }
  if (typeof price === "number") {
    return price;
  }
  const match = price.match(/\d+(?:\.\d+)?/);
  if (!match) {
    return undefined;
  }
  return Number(match[0]);
};

const clampConfidence = (confidence?: number) => {
  if (confidence === undefined || Number.isNaN(confidence)) {
    return 0.5;
  }
  return Math.max(0, Math.min(1, confidence));
};

const extractJsonPayload = <T>(text: string): T => {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) {
    throw new Error("Model response did not include JSON payload");
  }
  return JSON.parse(text.slice(start, end + 1)) as T;
};

const buildVisionPrompt = () =>
  `You are extracting product cards from a marketing flyer page.\n\nReturn JSON with shape:\n{\n  \"items\": [\n    {\n      \"productName\": string,\n      \"description\": string | null,\n      \"price\": number | string | null,\n      \"offer\": string | { \"type\": \"percent\" | \"amount\" | \"unknown\", \"value\": number } | null,\n      \"limit\": string | null,\n      \"quantity\": string | null,\n      \"confidence\": number,\n      \"bbox\": [number, number, number, number] | null\n    }\n  ]\n}\n\nRules:\n- Include every visible product tile or banner item.\n- Use numeric price values where possible.\n- Normalize offers to percent or dollar amounts; if unclear set offer to \"unknown\".\n- Use bbox as normalized coordinates [x1,y1,x2,y2] if possible.\n- Confidence is 0-1.\n- Return strictly valid JSON.`;

const buildLayoutPrompt = () =>
  `Identify each product tile or banner on the page and return their bounding boxes.\n\nReturn JSON with shape:\n{\n  \"tiles\": [\n    { \"bbox\": [number, number, number, number], \"label\": string | null }\n  ]\n}\n\nRules:\n- bbox values are normalized [x1,y1,x2,y2] between 0-1.\n- Include banners and tiles that contain product info.\n- Return strictly valid JSON.`;

const buildTileExtractionPrompt = (bbox?: [number, number, number, number]) =>
  `Extract the product attributes from the highlighted tile region in the flyer.\n\nReturn JSON with shape:\n{\n  \"items\": [\n    {\n      \"productName\": string,\n      \"description\": string | null,\n      \"price\": number | string | null,\n      \"offer\": string | { \"type\": \"percent\" | \"amount\" | \"unknown\", \"value\": number } | null,\n      \"limit\": string | null,\n      \"quantity\": string | null,\n      \"confidence\": number\n    }\n  ]\n}\n\nFocus on bbox ${
    bbox ? JSON.stringify(bbox) : "provided in context"
  } and ignore other tiles.\nReturn strictly valid JSON.`;

const callVisionModel = async (
  config: VisionModelConfig,
  pageImageUrl: string,
  prompt: string,
): Promise<string> => {
  const controller = new AbortController();
  const timeout = setTimeout(
    () => controller.abort("Vision model request timeout"),
    config.timeoutMs ?? defaultTimeoutMs,
  );

  const response = await fetch(config.endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${config.apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: config.model,
      input: [
        {
          role: "user",
          content: [
            { type: "input_text", text: prompt },
            { type: "input_image", image_url: pageImageUrl },
          ],
        },
      ],
      temperature: 0,
    }),
    signal: controller.signal,
  });

  clearTimeout(timeout);

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(
      `Vision model error (${response.status}): ${errorBody.slice(0, 200)}`,
    );
  }

  const responseJson = (await response.json()) as {
    output_text?: string;
    output?: Array<{ content?: Array<{ text?: string }> }>;
  };

  return (
    responseJson.output_text ?? responseJson.output?.[0]?.content?.[0]?.text ?? ""
  );
};

const normalizeItems = (
  items: VisionResponseShape["items"],
): ExtractionItem[] =>
  (items ?? [])
    .filter((item) => item.productName)
    .map((item) => ({
      productName: item.productName ?? "",
      description: item.description ?? undefined,
      price: normalizePrice(item.price ?? undefined),
      offer: normalizeOffer(item.offer ?? undefined),
      limit: item.limit ?? undefined,
      quantity: item.quantity ?? undefined,
      confidence: clampConfidence(item.confidence),
      bbox: item.bbox ?? undefined,
    }));

const cropTileImage = async (
  cropConfig: ImageCropConfig,
  imageUrl: string,
  bbox: [number, number, number, number],
): Promise<string> => {
  const controller = new AbortController();
  const timeout = setTimeout(
    () => controller.abort("Image crop request timeout"),
    cropConfig.timeoutMs ?? defaultTimeoutMs,
  );

  const response = await fetch(cropConfig.endpoint, {
    method: "POST",
    headers: {
      ...(cropConfig.apiKey ? { Authorization: `Bearer ${cropConfig.apiKey}` } : {}),
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ imageUrl, bbox }),
    signal: controller.signal,
  });

  clearTimeout(timeout);

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(
      `Image crop error (${response.status}): ${errorBody.slice(0, 200)}`,
    );
  }

  const payload = (await response.json()) as { imageUrl: string };
  return payload.imageUrl;
};

export function createVisionExtractionService(
  config: VisionModelConfig,
): ExtractionService {
  return {
    async extractPage(task: PageTask): Promise<ExtractionResult> {
      const outputText = await callVisionModel(
        config,
        task.pageImageUrl,
        buildVisionPrompt(),
      );
      const payload = extractJsonPayload<VisionResponseShape>(outputText);
      const items = normalizeItems(payload.items);

      return {
        campaignId: task.campaignId,
        pageNumber: task.pageNumber,
        items,
      };
    },
  };
}

export function createHybridExtractionService(
  config: HybridVisionConfig,
): ExtractionService {
  return {
    async extractPage(task: PageTask): Promise<ExtractionResult> {
      const layoutText = await callVisionModel(
        config,
        task.pageImageUrl,
        buildLayoutPrompt(),
      );
      const layoutPayload = extractJsonPayload<LayoutDetectionResponse>(layoutText);
      const tiles = (layoutPayload.tiles ?? []).slice(
        0,
        config.maxTilesPerPage ?? 50,
      );

      if (tiles.length === 0) {
        const fallbackOutput = await callVisionModel(
          config,
          task.pageImageUrl,
          buildVisionPrompt(),
        );
        const fallbackPayload =
          extractJsonPayload<VisionResponseShape>(fallbackOutput);
        return {
          campaignId: task.campaignId,
          pageNumber: task.pageNumber,
          items: normalizeItems(fallbackPayload.items),
        };
      }

      const itemResults: ExtractionItem[] = [];
      for (const tile of tiles) {
        const imageUrl = config.cropper
          ? await cropTileImage(config.cropper, task.pageImageUrl, tile.bbox)
          : task.pageImageUrl;
        const tilePrompt = buildTileExtractionPrompt(tile.bbox);
        const tileText = await callVisionModel(config, imageUrl, tilePrompt);
        const tilePayload =
          extractJsonPayload<VisionResponseShape>(tileText);
        const normalized = normalizeItems(tilePayload.items).map((item) => ({
          ...item,
          bbox: item.bbox ?? tile.bbox,
        }));
        itemResults.push(...normalized);
      }

      return {
        campaignId: task.campaignId,
        pageNumber: task.pageNumber,
        items: itemResults,
      };
    },
  };
}

export async function createPageTasksFromPdf(
  campaignId: string,
  pdfUrl: string,
  config: PdfRenderConfig,
): Promise<PageTask[]> {
  const controller = new AbortController();
  const timeout = setTimeout(
    () => controller.abort("PDF render request timeout"),
    config.timeoutMs ?? defaultTimeoutMs,
  );

  const response = await fetch(config.endpoint, {
    method: "POST",
    headers: {
      ...(config.apiKey ? { Authorization: `Bearer ${config.apiKey}` } : {}),
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ pdfUrl }),
    signal: controller.signal,
  });

  clearTimeout(timeout);

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(
      `PDF render error (${response.status}): ${errorBody.slice(0, 200)}`,
    );
  }

  const payload = (await response.json()) as {
    pages: Array<{ pageNumber: number; imageUrl: string }>;
  };

  return payload.pages.map((page) => ({
    campaignId,
    pageNumber: page.pageNumber,
    pageImageUrl: page.imageUrl,
  }));
}

const buildAirtableUrl = (config: AirtableConfig, offset?: string) => {
  const baseUrl = `https://api.airtable.com/v0/${config.baseId}/${encodeURIComponent(
    config.tableName,
  )}`;
  const params = new URLSearchParams();
  if (config.view) {
    params.set("view", config.view);
  }
  if (offset) {
    params.set("offset", offset);
  }
  return `${baseUrl}?${params.toString()}`;
};

export function createAirtableService(config: AirtableConfig): AirtableService {
  return {
    async fetchCampaignProducts(_campaignId: string): Promise<AirtableProduct[]> {
      const products: AirtableProduct[] = [];
      let offset: string | undefined = undefined;

      do {
        const response = await fetch(buildAirtableUrl(config, offset), {
          headers: {
            Authorization: `Bearer ${config.apiKey}`,
          },
        });

        if (!response.ok) {
          const errorBody = await response.text();
          throw new Error(
            `Airtable error (${response.status}): ${errorBody.slice(0, 200)}`,
          );
        }

        const payload = (await response.json()) as {
          records: Array<{ id: string; fields: Record<string, unknown> }>;
          offset?: string;
        };

        for (const record of payload.records) {
          const fields = record.fields;
          const productName = String(fields[config.fieldMap.productName] ?? "");
          if (!productName) {
            continue;
          }

          products.push({
            id: record.id,
            sku: config.fieldMap.sku
              ? String(fields[config.fieldMap.sku] ?? "")
              : undefined,
            productName,
            description: config.fieldMap.description
              ? String(fields[config.fieldMap.description] ?? "")
              : undefined,
            price: config.fieldMap.price
              ? normalizePrice(String(fields[config.fieldMap.price] ?? ""))
              : undefined,
            offer: config.fieldMap.offer
              ? normalizeOffer(String(fields[config.fieldMap.offer] ?? ""))
              : undefined,
            limit: config.fieldMap.limit
              ? String(fields[config.fieldMap.limit] ?? "")
              : undefined,
            quantity: config.fieldMap.quantity
              ? String(fields[config.fieldMap.quantity] ?? "")
              : undefined,
          });
        }

        offset = payload.offset;
      } while (offset);

      return products;
    },
  };
}

export async function runPdfCampaignValidation(
  campaignId: string,
  pdfUrl: string,
  visionConfig: HybridVisionConfig,
  airtableConfig: AirtableConfig,
  pdfConfig: PdfRenderConfig,
  pipelineOptions?: Partial<PipelineOptions>,
) {
  const tasks = await createPageTasksFromPdf(campaignId, pdfUrl, pdfConfig);
  const extractionService = createHybridExtractionService(visionConfig);
  const airtableService = createAirtableService(airtableConfig);
  return runCampaignValidation(
    tasks,
    extractionService,
    airtableService,
    pipelineOptions,
  );
}

export async function runSinglePageValidation(
  campaignId: string,
  pageNumber: number,
  pageImageUrl: string,
  visionConfig: HybridVisionConfig,
  airtableConfig: AirtableConfig,
  pipelineOptions?: Partial<PipelineOptions>,
) {
  const task: PageTask = { campaignId, pageNumber, pageImageUrl };
  const extractionService = createHybridExtractionService({
    ...visionConfig,
    maxTilesPerPage: visionConfig.maxTilesPerPage ?? 40,
  });
  const airtableService = createAirtableService(airtableConfig);
  return runCampaignValidation(
    [task],
    extractionService,
    airtableService,
    pipelineOptions,
  );
}
