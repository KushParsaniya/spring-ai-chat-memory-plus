package dev.kush.springaichatmemoryplus.api;

import dev.kush.springaichatmemoryplus.domain.advisor.FactExtractionChatMemoryAdvisor;
import dev.kush.springaichatmemoryplus.domain.advisor.HybridChatMemoryAdvisor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.SimpleLoggerAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.web.bind.annotation.*;

import java.util.Map;
import java.util.UUID;

import static org.springframework.ai.chat.memory.ChatMemory.CONVERSATION_ID;

@RestController
@RequestMapping("/api/chat")
class ChatController {

    private final ChatClient chatClient;

    ChatController(ChatClient.Builder builder, ChatMemory chatMemory, VectorStore vectorStore) {

        // Initialize the specialized memory advisor
        // We pass the builder so the advisor can create its own internal client for analysis
        var hybridChatAdvisor = HybridChatMemoryAdvisor.builder(chatMemory, vectorStore)
                .topK(5)
                .build();

        var factExtractionAdvisor = FactExtractionChatMemoryAdvisor.builder(chatMemory, vectorStore, builder.clone())
                .topK(5)
                .build();

        this.chatClient = builder
                .defaultAdvisors(
                        new SimpleLoggerAdvisor(),
                        factExtractionAdvisor
                )
                .build();
    }

    @GetMapping
    String chat(@RequestBody String message,
                @RequestHeader("conversation-id") String conversationId,
                @RequestHeader("user-id") Long userId) {

        return chatClient.prompt()
                .user(message)
                .advisors(advisorSpec -> advisorSpec.params(Map.of(
                        CONVERSATION_ID, conversationId,
                        "userId", userId
                )))
                .call()
                .content();
    }

    @GetMapping("/init")
    String init() {
        return UUID.randomUUID().toString();
    }
}