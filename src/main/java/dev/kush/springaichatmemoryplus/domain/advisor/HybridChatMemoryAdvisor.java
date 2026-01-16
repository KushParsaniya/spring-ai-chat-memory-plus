package dev.kush.springaichatmemoryplus.domain.advisor;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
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
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * A hybrid advisor that orchestrates both Short-Term Memory (via {@link ChatMemory})
 * and Long-Term Memory (via {@link VectorStore}).
 * <p>
 * This advisor combines the immediate context of recent conversations with the
 * semantic retrieval capabilities of a vector store for long-term persistence.
 *
 * <ul>
 *     <li><b>Short-Term:</b> Uses {@link ChatMemory} to maintain the exact history of the current conversation.</li>
 *     <li><b>Long-Term:</b> Uses {@link VectorStore} to retrieve relevant past information based on semantic similarity and save all interactions.</li>
 * </ul>
 *
 * @see org.springframework.ai.chat.client.advisor.PromptChatMemoryAdvisor
 * @see org.springframework.ai.chat.client.advisor.vectorstore.VectorStoreChatMemoryAdvisor
 */
public final class HybridChatMemoryAdvisor implements BaseChatMemoryAdvisor {

    private static final Logger logger = LoggerFactory.getLogger(HybridChatMemoryAdvisor.class);

    private static final PromptTemplate DEFAULT_SYSTEM_PROMPT_TEMPLATE = new PromptTemplate("""
            {instructions}

            Use the long term conversation memory from the LONG_TERM_MEMORY section and the recent interaction history from the SHORT_TERM_MEMORY section to provide accurate and context-aware answers.

            ---------------------
            LONG_TERM_MEMORY:
            {long_term_memory}
            ---------------------

            ---------------------
            SHORT_TERM_MEMORY (Recent Conversation):
            {short_term_memory}
            ---------------------
            """);

    public static final String DEFAULT_USER_ID_CONTEXT_KEY = "userId";
    private static final int DEFAULT_TOP_K = 5;

    private final PromptTemplate systemPromptTemplate;
    private final String defaultConversationId;
    private final String contextKeyForUserId;
    private final int order;
    private final Scheduler scheduler;
    private final int topK;

    private final ChatMemory chatMemory;
    private final VectorStore vectorStore;

    private HybridChatMemoryAdvisor(ChatMemory chatMemory,
                                    VectorStore vectorStore,
                                    String defaultConversationId,
                                    String contextKeyForUserId,
                                    int order,
                                    int topK,
                                    Scheduler scheduler,
                                    PromptTemplate systemPromptTemplate) {
        Assert.notNull(chatMemory, "chatMemory cannot be null");
        Assert.notNull(vectorStore, "vectorStore cannot be null");
        Assert.hasText(defaultConversationId, "defaultConversationId cannot be null or empty");
        Assert.hasText(contextKeyForUserId, "contextKeyForUserId cannot be null or empty");
        Assert.notNull(scheduler, "scheduler cannot be null");
        Assert.notNull(systemPromptTemplate, "systemPromptTemplate cannot be null");

        this.chatMemory = chatMemory;
        this.vectorStore = vectorStore;
        this.defaultConversationId = defaultConversationId;
        this.contextKeyForUserId = contextKeyForUserId;
        this.order = order;
        this.topK = topK;
        this.scheduler = scheduler;
        this.systemPromptTemplate = systemPromptTemplate;
    }

    public static Builder builder(ChatMemory chatMemory, VectorStore vectorStore) {
        return new Builder(chatMemory, vectorStore);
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

        if (logger.isDebugEnabled()) {
            logger.debug("[HybridChatMemoryAdvisor] Retrieving memory for conversationId: {}, userId: {}", conversationId, userId);
        }

        // 1. Retrieve Short-Term Memory
        List<Message> shortTermMessages = this.chatMemory.get(conversationId);
        String shortTermMemoryStr = shortTermMessages.stream()
                .filter(m -> m.getMessageType() == MessageType.USER || m.getMessageType() == MessageType.ASSISTANT)
                .map(m -> m.getMessageType() + ":" + m.getText())
                .collect(Collectors.joining(System.lineSeparator()));

        // 2. Retrieve Long-Term Memory (Directly from VectorStore)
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

        // 3. Augment the System Message
        SystemMessage systemMessage = request.prompt().getSystemMessage();
        String augmentedSystemText = this.systemPromptTemplate.render(Map.of(
                "instructions", systemMessage.getText(),
                "long_term_memory", longTermMemoryStr != null ? longTermMemoryStr : "",
                "short_term_memory", shortTermMemoryStr
        ));

        // 4. Create new request
        ChatClientRequest processedRequest = request.mutate()
                .prompt(request.prompt().augmentSystemMessage(augmentedSystemText))
                .build();

        // 5. Add current User Message to Short-Term Memory and Long-Term Memory
        UserMessage userMessage = processedRequest.prompt().getUserMessage();
        if (userMessage != null) {
            this.chatMemory.add(conversationId, userMessage);
            if (userId != 0L) {
                this.vectorStore.write(toDocuments(List.of(userMessage), userId, conversationId));
            }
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
            // Add to Short-Term Memory
            this.chatMemory.add(conversationId, assistantMessages);

            // Add to Long-Term Memory (if applicable)
            if (userId != 0L) {
                this.vectorStore.write(toDocuments(assistantMessages, userId, conversationId));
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

    private List<Document> toDocuments(List<Message> messages, Long userId, String conversationId) {
        return messages.stream()
                .filter(m -> m.getMessageType() == MessageType.USER || m.getMessageType() == MessageType.ASSISTANT)
                .map(message -> {
                    Map<String, Object> metadata = new HashMap<>(
                            message.getMetadata() != null ? message.getMetadata() : new HashMap<>());
                    metadata.put("userId", userId);
                    metadata.put(ChatMemory.CONVERSATION_ID, conversationId);
                    metadata.put("messageType", message.getMessageType().name());

                    return Document.builder()
                            .text(message.getText())
                            .metadata(metadata)
                            .build();
                })
                .toList();
    }

    /**
     * Builder for HybridChatMemoryAdvisor.
     */
    public static final class Builder {
        private final ChatMemory chatMemory;
        private final VectorStore vectorStore;

        private PromptTemplate systemPromptTemplate = DEFAULT_SYSTEM_PROMPT_TEMPLATE;
        private String conversationId = ChatMemory.DEFAULT_CONVERSATION_ID;
        private String contextKeyForUserId = DEFAULT_USER_ID_CONTEXT_KEY;
        private int order = Advisor.DEFAULT_CHAT_MEMORY_PRECEDENCE_ORDER;
        private int topK = DEFAULT_TOP_K;
        private Scheduler scheduler = BaseAdvisor.DEFAULT_SCHEDULER;

        private Builder(ChatMemory chatMemory, VectorStore vectorStore) {
            this.chatMemory = chatMemory;
            this.vectorStore = vectorStore;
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

        public HybridChatMemoryAdvisor build() {
            return new HybridChatMemoryAdvisor(
                    this.chatMemory,
                    this.vectorStore,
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