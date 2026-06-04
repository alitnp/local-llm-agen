import { ChatOllama } from "@langchain/ollama";
import { TavilySearch } from "@langchain/tavily";
import {
	createAgent,
	llmToolSelectorMiddleware,
	todoListMiddleware,
	tool,
} from "langchain";
import * as z from "zod";

const normalizeCity = (value: string): string =>
	value
		.toLowerCase()
		.replace(/[^a-z0-9\s]/g, " ")
		.replace(/\s+/g, " ")
		.trim();

const cityMentioned = (
	city: string,
	value?: string | null,
): boolean => {
	if (!value) {
		return false;
	}
	const target = normalizeCity(city);
	const source = normalizeCity(value);
	return source.includes(target);
};

type NormalizedWeatherResult = {
	city: string;
	country: string;
	temperatureC: number | null;
	humidityPercent: number | null;
	condition: string;
	source: "open-meteo" | "tavily";
	reliability: "high" | "medium";
	matchedResultsCount: number;
	notes: string;
};

const fetchDirectWeather = async (
	city: string,
): Promise<NormalizedWeatherResult | null> => {
	const geocodeUrl = new URL(
		"https://geocoding-api.open-meteo.com/v1/search",
	);
	geocodeUrl.searchParams.set("name", city);
	geocodeUrl.searchParams.set("count", "5");
	geocodeUrl.searchParams.set("language", "en");
	geocodeUrl.searchParams.set("format", "json");

	const geocodeResponse = await fetch(geocodeUrl);
	if (!geocodeResponse.ok) {
		return null;
	}

	const geocodeJson = (await geocodeResponse.json()) as {
		results?: Array<{
			name: string;
			country?: string;
			latitude: number;
			longitude: number;
		}>;
	};

	const candidates = geocodeJson.results ?? [];
	const exactCity = candidates.find((candidate) =>
		cityMentioned(city, candidate.name),
	);
	const picked = exactCity ?? candidates[0];
	if (!picked) {
		return null;
	}

	const weatherUrl = new URL(
		"https://api.open-meteo.com/v1/forecast",
	);
	weatherUrl.searchParams.set(
		"latitude",
		String(picked.latitude),
	);
	weatherUrl.searchParams.set(
		"longitude",
		String(picked.longitude),
	);
	weatherUrl.searchParams.set(
		"current",
		"temperature_2m,relative_humidity_2m,weather_code",
	);

	const weatherResponse = await fetch(weatherUrl);
	if (!weatherResponse.ok) {
		return null;
	}

	const weatherJson = (await weatherResponse.json()) as {
		current?: {
			temperature_2m?: number;
			relative_humidity_2m?: number;
			weather_code?: number;
		};
	};

	const weatherCode = weatherJson.current?.weather_code;
	const weatherDescription =
		weatherCode === 0
			? "Clear"
			: weatherCode === 1 || weatherCode === 2
				? "Partly cloudy"
				: weatherCode === 3
					? "Overcast"
					: weatherCode !== undefined
						? `Weather code ${weatherCode}`
						: "Unknown";

	return {
		city: picked.name,
		country: picked.country ?? "Unknown",
		temperatureC:
			typeof weatherJson.current?.temperature_2m === "number"
				? weatherJson.current.temperature_2m
				: null,
		humidityPercent:
			typeof weatherJson.current?.relative_humidity_2m ===
			"number"
				? weatherJson.current.relative_humidity_2m
				: null,
		condition: weatherDescription,
		source: "open-meteo",
		reliability: "high",
		matchedResultsCount: 1,
		notes: "Fetched from direct weather API.",
	};
};

const extractTavilyJsonText = (
	value: unknown,
): string | null => {
	if (typeof value !== "string") {
		return null;
	}
	const trimmed = value.trim();
	if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
		return null;
	}
	return trimmed;
};

const getWeatherFromTavily = async (
	city: string,
): Promise<NormalizedWeatherResult> => {
	const tavilySearch = new TavilySearch({
		tavilyApiKey: process.env.TAVILY_API_KEY,
		maxResults: 6,
		topic: "general",
		includeRawContent: false,
	});

	const tavilyResponse = await tavilySearch._call({
		query: `current weather in ${city}`,
	});

	const textPayload = extractTavilyJsonText(tavilyResponse);
	const parsed = textPayload
		? (JSON.parse(textPayload) as {
				results?: Array<{
					title?: string;
					url?: string;
					content?: string;
				}>;
			})
		: { results: [] };

	const filteredResults = (parsed.results ?? []).filter(
		(result) => {
			const hasMention =
				cityMentioned(city, result.title) ||
				cityMentioned(city, result.url) ||
				cityMentioned(city, result.content);
			return hasMention;
		},
	);

	if (!filteredResults.length) {
		return {
			city,
			country: "Unknown",
			temperatureC: null,
			humidityPercent: null,
			condition: "Unknown",
			source: "tavily",
			reliability: "medium",
			matchedResultsCount: 0,
			notes:
				"No relevant Tavily results matched requested city name.",
		};
	}

	const first = filteredResults[0];
	return {
		city,
		country: "Unknown",
		temperatureC: null,
		humidityPercent: null,
		condition: "Unstructured web result",
		source: "tavily",
		reliability: "medium",
		matchedResultsCount: filteredResults.length,
		notes: `${first.title ?? "Matched result"} (${first.url ?? "no-url"})`,
	};
};

const getWeather = tool(
	async (input) => {
		console.log(
			"Fetching weather information for:",
			input.city,
		);

		const direct = await fetchDirectWeather(input.city);
		if (direct) {
			return direct;
		}

		return getWeatherFromTavily(input.city);
	},
	{
		name: "get_weather",
		description:
			"Get weather for a given city. Uses direct API first and falls back to filtered web results.",
		schema: z.object({
			city: z
				.string()
				.describe("The city to get the weather for"),
		}),
	},
);

const llm = new ChatOllama({
	model: "gemma4:latest",
});
const llmStructure = new ChatOllama({
	model: "gemma4:latest",
});

// const llm = new ChatGoogleGenerativeAI({
// 	model: "gemini-3.5-flash",
// });

const agent = createAgent({
	model: llmStructure,
	// model: "ollama:gemma4:latest",
	tools: [getWeather],
	systemPrompt: `You are a helpful assistant that provides weather information based on web search results. Use the get_weather tool to fetch the current weather for a specified city.`,
	middleware: [
		todoListMiddleware(),
		llmToolSelectorMiddleware({
			model: llm,
			maxTools: 3,
			// alwaysInclude: ["search"],
		}),
	],
	// responseFormat: toolStrategy(weatherResponseSchema),
	// checkpointer: new MemorySaver(),
});

for await (const [token, metadata] of await agent.stream(
	{
		messages: [
			{
				role: "user",
				content:
					"What is the weather in Tehran and Hamedan cities of Iran?",
			},
		],
	},
	{ streamMode: "messages" },
)) {
	if (!token.contentBlocks) {
		process.stdout.write(`\n`);
		continue;
	}
	// console.log(token.contentBlocks);

	const reasoning = token.contentBlocks.filter(
		(b) => b.type === "reasoning",
	);
	const text = token.contentBlocks.filter(
		(b) => b.type === "text",
	);
	const tool_calls = token.contentBlocks.filter(
		(b) => b.type === "tool_call",
	);
	if (tool_calls.length) {
		console.log("\nTool Calls:", tool_calls);
	}
	for (const block of reasoning) {
		process.stdout.write(`${block.reasoning}`);
	}
	for (const block of text) {
		process.stdout.write(block.text);
	}
}
