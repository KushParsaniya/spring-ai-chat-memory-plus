package dev.kush.springaichatmemoryplus.domain.advisor;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientMessageAggregator;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.api.*;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.util.Assert;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Scheduler;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * An intelligent advisor that maintains full short-term context while selectively
 * extracting important facts into long-term memory using a secondary LLM call.
 * <p>
 * <b>Strategy:</b>
 * <ul>
 *     <li><b>Short-Term:</b> Keeps full fidelity of recent messages (via {@link ChatMemory}).</li>
 *     <li><b>Long-Term:</b> Uses a {@link ChatClient} to analyze the interaction after it completes.
 *         Only permanent facts (preferences, specific details) are saved to {@link VectorStore}.
 *     </li>
 * </ul>
 * <p>
 * This approach reduces noise in the vector store by only persisting actionable facts
 * rather than raw conversation logs.
 *
 * @see org.springframework.ai.chat.client.advisor.PromptChatMemoryAdvisor
 */
public final class FactExtractionChatMemoryAdvisor implements BaseChatMemoryAdvisor {

    private static final Logger logger = LoggerFactory.getLogger(FactExtractionChatMemoryAdvisor.class);

    public static final String DEFAULT_USER_ID_CONTEXT_KEY = "userId";
    private static final String CONTEXT_KEY_USER_PROMPT = "fact_extraction_advisor_user_prompt";
    private static final int DEFAULT_TOP_K = 5;

    private static final PromptTemplate DEFAULT_SYSTEM_PROMPT_TEMPLATE = new PromptTemplate("""
            {instructions}

            Use the extracted long-term knowledge from the LONG_TERM_MEMORY section and the recent interaction history from the SHORT_TERM_MEMORY section to provide accurate, personalized answers.

            ---------------------
            LONG_TERM_MEMORY (Permanent Facts):
            {long_term_memory}
            ---------------------

            ---------------------
            SHORT_TERM_MEMORY (Recent Conversation):
            {short_term_memory}
            ---------------------
            """);

    private static final String EVALUATION_PROMPT_TEXT = """
            Analyze the following interaction between a User and an AI.

            USER: {user_text}
            AI: {assistant_text}

            Task:
            1. Decide if this interaction contains permanent information, user preferences, specific details, or facts that should be remembered for the future.
            2. If it is just chit-chat (e.g., "Hello", "Thanks"), simple acknowledgments, or temporary questions, set 'shouldSave' to false.
            3. If 'shouldSave' is true, summarize the key information into a single, standalone factual statement in 'conciseFact' (e.g., "User prefers Python over Java").
            """;

    private final PromptTemplate systemPromptTemplate;
    private final String defaultConversationId;
    private final String contextKeyForUserId;
    private final int order;
    private final Scheduler scheduler;
    private final int topK;

    private final ChatMemory chatMemory;
    private final VectorStore vectorStore;
    private final ChatClient memoryEvaluatorClient;

    private FactExtractionChatMemoryAdvisor(ChatMemory chatMemory,
                                            VectorStore vectorStore,
                                            ChatClient.Builder chatClientBuilder,
                                            String defaultConversationId,
                                            String contextKeyForUserId,
                                            int order,
                                            int topK,
                                            Scheduler scheduler,
                                            PromptTemplate systemPromptTemplate) {
        Assert.notNull(chatMemory, "chatMemory cannot be null");
        Assert.notNull(vectorStore, "vectorStore cannot be null");
        Assert.notNull(chatClientBuilder, "chatClientBuilder cannot be null");
        Assert.hasText(defaultConversationId, "defaultConversationId cannot be null or empty");
        Assert.hasText(contextKeyForUserId, "contextKeyForUserId cannot be null or empty");
        Assert.notNull(scheduler, "scheduler cannot be null");
        Assert.notNull(systemPromptTemplate, "systemPromptTemplate cannot be null");

        this.chatMemory = chatMemory;
        this.vectorStore = vectorStore;
        // Build a dedicated client for memory operations
        this.memoryEvaluatorClient = chatClientBuilder.build();
        this.defaultConversationId = defaultConversationId;
        this.contextKeyForUserId = contextKeyForUserId;
        this.order = order;
        this.topK = topK;
        this.scheduler = scheduler;
        this.systemPromptTemplate = systemPromptTemplate;
    }

    public static Builder builder(ChatMemory chatMemory, VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
        return new Builder(chatMemory, vectorStore, chatClientBuilder);
    }

    @Override
    public int getOrder() {
        return this.order;
    }

    @Override
    public Scheduler getScheduler() {
        return this.scheduler;
    }

    @Override
    public ChatClientRequest before(ChatClientRequest request, AdvisorChain advisorChain) {
        String conversationId = getConversationId(request.context(), this.defaultConversationId);
        Long userId = getUserIdFromContext(request.context());

        // 1. Retrieve Short-Term Memory (Full Context)
        List<Message> shortTermMessages = this.chatMemory.get(conversationId);
        String shortTermMemoryStr = shortTermMessages.stream()
                .filter(m -> m.getMessageType() == MessageType.USER || m.getMessageType() == MessageType.ASSISTANT)
                .map(m -> m.getMessageType() + ":" + m.getText())
                .collect(Collectors.joining(System.lineSeparator()));

        // 2. Retrieve Long-Term Memory (Relevant Facts from VectorStore)
        String query = request.prompt().getUserMessage() != null ? request.prompt().getUserMessage().getText() : "";
        String longTermMemoryStr = "";

        if (userId != 0L) {
            String filter = "userId == " + userId;
            SearchRequest searchRequest = SearchRequest.builder()
                    .query(query)
                    .topK(this.topK)
                    .filterExpression(filter)
                    .build();

            List<Document> documents = this.vectorStore.similaritySearch(searchRequest);
            if (documents != null) {
                longTermMemoryStr = documents.stream()
                        .map(Document::getText)
                        .collect(Collectors.joining(System.lineSeparator()));
            }
        }

        // 3. Augment System Message
        SystemMessage systemMessage = request.prompt().getSystemMessage();
        String augmentedSystemText = this.systemPromptTemplate.render(Map.of(
                "instructions", systemMessage.getText(),
                "long_term_memory", longTermMemoryStr != null ? longTermMemoryStr : "",
                "short_term_memory", shortTermMemoryStr
        ));

        ChatClientRequest processedRequest = request.mutate()
                .prompt(request.prompt().augmentSystemMessage(augmentedSystemText))
                .build();

        // 4. Update Short-Term Memory & Prepare Context
        UserMessage userMessage = processedRequest.prompt().getUserMessage();
        if (userMessage != null) {
            this.chatMemory.add(conversationId, userMessage);
            // Pass user text to 'after' phase for evaluation
            processedRequest.context().put(CONTEXT_KEY_USER_PROMPT, userMessage.getText());
        }

        return processedRequest;
    }

    @Override
    public ChatClientResponse after(ChatClientResponse response, AdvisorChain advisorChain) {
        String conversationId = getConversationId(response.context(), this.defaultConversationId);
        Long userId = getUserIdFromContext(response.context());

        List<Message> assistantMessages = response.chatResponse() != null
                ? response.chatResponse().getResults().stream()
                .map(g -> (Message) g.getOutput())
                .toList()
                : new ArrayList<>();

        if (!assistantMessages.isEmpty()) {
            // 1. Always add to Short-Term Memory
            this.chatMemory.add(conversationId, assistantMessages);

            // 2. Conditionally Extract and Save to Long-Term Memory
            if (userId != 0L) {
                Object userPromptObj = response.context().get(CONTEXT_KEY_USER_PROMPT);
                if (userPromptObj != null) {
                    String userText = userPromptObj.toString();
                    String assistantText = assistantMessages.stream()
                            .map(Message::getText)
                            .collect(Collectors.joining("\n"));

                    // Evaluate and save if valuable
                    processLongTermMemory(userId, conversationId, userText, assistantText);
                }
            }
        }

        return response;
    }

    @Override
    public Flux<ChatClientResponse> adviseStream(ChatClientRequest request, StreamAdvisorChain streamAdvisorChain) {
        return Mono.just(request)
                .publishOn(this.getScheduler())
                .map(req -> this.before(req, streamAdvisorChain))
                .flatMapMany(streamAdvisorChain::nextStream)
                .transform(flux -> new ChatClientMessageAggregator().aggregateChatClientResponse(flux,
                        response -> this.after(response, streamAdvisorChain)));
    }

    /**
     * Internal method to call the LLM and evaluate if memory should be persisted.
     */
    private void processLongTermMemory(Long userId, String conversationId, String userText, String assistantText) {
        // Structured output record
        record MemoryDecision(boolean shouldSave, String conciseFact) {
        }

        try {
            MemoryDecision decision = memoryEvaluatorClient.prompt()
                    .user(u -> u.text(EVALUATION_PROMPT_TEXT)
                            .param("user_text", userText)
                            .param("assistant_text", assistantText))
                    .call()
                    .entity(MemoryDecision.class);

            if (decision != null && decision.shouldSave() && decision.conciseFact() != null && !decision.conciseFact().isBlank()) {
                logger.info("Extracted new fact for user {}: {}", userId, decision.conciseFact());

                // Create document for long-term memory
                Document memoryDoc = Document.builder()
                        .text("FACT: " + decision.conciseFact())
                        .metadata(Map.of(
                                "userId", userId,
                                ChatMemory.CONVERSATION_ID, conversationId,
                                "messageType", "FACT"
                        ))
                        .build();

                this.vectorStore.write(List.of(memoryDoc));
            } else {
                logger.debug("Interaction deemed transient; not saved to long-term memory.");
            }

        } catch (Exception e) {
            // Fail silently or log warn so we don't disrupt the main chat flow
            logger.warn("Failed to evaluate memory persistence for user {}", userId, e);
        }
    }

    private Long getUserIdFromContext(Map<String, Object> context) {
        Object userIdObj = context.get(this.contextKeyForUserId);
        if (userIdObj == null) {
            return 0L;
        }
        try {
            return Long.parseLong(userIdObj.toString());
        } catch (NumberFormatException e) {
            logger.warn("Failed to parse userId from context key '{}': {}", this.contextKeyForUserId, userIdObj);
            return 0L;
        }
    }

    /**
     * Builder for FactExtractionChatMemoryAdvisor.
     */
    public static final class Builder {
        private final ChatMemory chatMemory;
        private final VectorStore vectorStore;
        private final ChatClient.Builder chatClientBuilder;

        private PromptTemplate systemPromptTemplate = DEFAULT_SYSTEM_PROMPT_TEMPLATE;
        private String conversationId = ChatMemory.DEFAULT_CONVERSATION_ID;
        private String contextKeyForUserId = DEFAULT_USER_ID_CONTEXT_KEY;
        private int order = Advisor.DEFAULT_CHAT_MEMORY_PRECEDENCE_ORDER;
        private int topK = DEFAULT_TOP_K;
        private Scheduler scheduler = BaseAdvisor.DEFAULT_SCHEDULER;

        private Builder(ChatMemory chatMemory, VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
            this.chatMemory = chatMemory;
            this.vectorStore = vectorStore;
            this.chatClientBuilder = chatClientBuilder;
        }

        public Builder systemPromptTemplate(PromptTemplate systemPromptTemplate) {
            this.systemPromptTemplate = systemPromptTemplate;
            return this;
        }

        public Builder defaultConversationId(String conversationId) {
            this.conversationId = conversationId;
            return this;
        }

        public Builder contextKeyForUserId(String key) {
            this.contextKeyForUserId = key;
            return this;
        }

        public Builder topK(int topK) {
            this.topK = topK;
            return this;
        }

        public Builder order(int order) {
            this.order = order;
            return this;
        }

        public Builder scheduler(Scheduler scheduler) {
            this.scheduler = scheduler;
            return this;
        }

        public FactExtractionChatMemoryAdvisor build() {
            return new FactExtractionChatMemoryAdvisor(
                    this.chatMemory,
                    this.vectorStore,
                    this.chatClientBuilder,
                    this.conversationId,
                    this.contextKeyForUserId,
                    this.order,
                    this.topK,
                    this.scheduler,
                    this.systemPromptTemplate
            );
        }
    }
}