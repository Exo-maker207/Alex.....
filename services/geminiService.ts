import { GoogleGenAI, Type } from "@google/genai";
import { Question } from '../types';

const MAX_QUESTIONS = 10;

// Helper to generate an image for a single prompt
const generateImage = async (prompt: string): Promise<string | undefined> => {
  if (!prompt) return undefined;
  
  try {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    const response = await ai.models.generateContent({
      model: 'gemini-2.5-flash-image',
      contents: {
        parts: [{ text: `Create a simple, clear, high-quality educational illustration in a flat vector art style suitable for a primary school student. 
Subject: ${prompt}. 
Background: White. 
Style: Colorful but simple, easy to understand.
IMPORTANT CONSTRAINT: Do NOT include any text, numbers, words, letters, or labels inside the image. The image must be purely visual. Do NOT include the answer visual if it gives it away too easily, just the context.` }],
      },
    });

    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) {
        return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
      }
    }
  } catch (error) {
    console.warn(`Failed to generate image for prompt: "${prompt}"`, error);
    return undefined;
  }
  return undefined;
};

export const generateQuizQuestions = async (subject: string, level: string, lessonUnit: string, lessonContent: string): Promise<Question[]> => {
  try {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

    let promptContext = "";
    if (lessonContent && lessonContent.trim().length > 0) {
        promptContext = `**Lesson Content:**
---
${lessonContent}
---`;
    } else {
        // Fallback for when no content is provided (e.g. Primary 1)
        promptContext = `Note: No specific lesson text was provided. Please generate questions based on your knowledge of the standard curriculum for ${subject} at ${level} level regarding the topic "${lessonUnit}". 
        
        For context, align with the Rwandan Competence Based Curriculum (CBC) or similar international standards for ${level} where applicable.`;
    }

    const response = await ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: `You are an assistant creating a quiz for a ${level} ${subject} class.
Your task is to generate ${MAX_QUESTIONS} multiple-choice questions based on the provided lesson material or topic.

**Lesson Unit:** "${lessonUnit}"

${promptContext}

**Requirements for each question:**
1.  The question must be simple, clear, and suitable for a ${level} student.
2.  There must be exactly four multiple-choice options.
3.  One option must be clearly the correct answer.
4.  The correct answer must be one of the provided options.
5.  **IMAGES/DIAGRAMS:** Primary level students learn best with visuals. 
    *   **Encouragement:** Please generate an 'imagePrompt' for ANY question where a visual would help (e.g., "Which shape is this?", "Count the apples", "Identify the animal", "What comes next in the pattern?", "Select the correct color"). Aim for visuals in at least 50% of questions if appropriate for the subject.
    *   **CRITICAL:** The description must NOT ask for text, numbers, or the answer to be written in the image.
    *   Example: "A triangle with a right angle" (Good). "A triangle with the word 'Right Angle' written on it" (Bad).
    *   If no image is strictly necessary, leave 'imagePrompt' empty.
6.  **FORMATTING:** Do NOT include trailing periods (dots) at the end of the options or the correct answer. The options must NOT end with a period. (e.g., use "4" instead of "4.", use "Blue" instead of "Blue.").

**Very Important Instruction:**
You must generate a **completely new and different set of questions** each time you receive this prompt, even if the lesson content is the same. Do not repeat questions from previous generations.`,
        config: {
            temperature: 0.7,
            responseMimeType: "application/json",
            responseSchema: {
                type: Type.OBJECT,
                properties: {
                    questions: {
                        type: Type.ARRAY,
                        description: `A list of ${MAX_QUESTIONS} quiz questions.`,
                        items: {
                            type: Type.OBJECT,
                            properties: {
                                questionText: {
                                    type: Type.STRING,
                                    description: 'The question being asked.',
                                },
                                options: {
                                    type: Type.ARRAY,
                                    description: 'A list of exactly 4 possible answers. Answers must NOT have a trailing period.',
                                    items: {
                                        type: Type.STRING
                                    }
                                },
                                correctAnswer: {
                                    type: Type.STRING,
                                    description: 'The correct answer, matching one of the options. Must NOT have a trailing period.'
                                },
                                imagePrompt: {
                                    type: Type.STRING,
                                    description: 'Optional description for an image/diagram if needed for the question.',
                                    nullable: true
                                }
                            },
                            required: ["questionText", "options", "correctAnswer"]
                        }
                    }
                },
                required: ["questions"]
            }
        }
    });

    const jsonResponse = JSON.parse(response.text);
    
    if (jsonResponse.questions && Array.isArray(jsonResponse.questions)) {
      if (jsonResponse.questions.length === 0) {
        throw new Error("No questions were returned. Please try adjusting your lesson content.");
      }
      
      const questionsRaw = jsonResponse.questions as Question[];
      
      // Post-process to generate images where requested and clean text.
      // We use batch processing to avoid hitting rate limits with multiple parallel image generation requests.
      const processedQuestions: Question[] = [];
      const BATCH_SIZE = 3;

      for (let i = 0; i < questionsRaw.length; i += BATCH_SIZE) {
          const batch = questionsRaw.slice(i, i + BATCH_SIZE);
          const batchResults = await Promise.all(batch.map(async (q) => {
            let imageUrl = undefined;
            // Check for non-empty prompt to avoid wasted API calls
            if (q.imagePrompt && q.imagePrompt.trim() !== "") {
                imageUrl = await generateImage(q.imagePrompt);
            }

            // Aggressively clean trailing periods and whitespace from options and correct answer
            const cleanText = (text: string) => text.replace(/(\.|\s)+$/, "");

            return { 
                ...q, 
                imageUrl,
                options: q.options.map(cleanText),
                correctAnswer: cleanText(q.correctAnswer)
            };
          }));
          processedQuestions.push(...batchResults);
      }

      return processedQuestions;
    } else {
      throw new Error("Invalid response format from the service.");
    }
  } catch (error) {
    console.error("Error generating quiz questions:", error);
    if (error instanceof Error && error.message.includes("Invalid response format")) {
        throw new Error("The application had trouble understanding the response. Please try again.");
    }
    // A more user-friendly error message
    throw new Error("The application couldn't create the quiz. This might be due to a connection issue or a problem with the provided lesson content. Please check your content and try again.");
  }
};