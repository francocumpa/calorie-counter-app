const express = require('express');
const multer = require('multer');
const cors = require('cors');
const dotenv = require('dotenv');
const { GoogleGenerativeAI, HarmCategory, HarmBlockThreshold } = require('@google/generative-ai');

dotenv.config();

const app = express();
const port = process.env.PORT || 5000;

app.use(cors());
app.use(express.json());

const storage = multer.memoryStorage(); // Store image in memory
const upload = multer({ storage: storage });

// Configure Gemini API
const API_KEY = process.env.GOOGLE_API_KEY;
if (!API_KEY) {
    console.error('GOOGLE_API_KEY is not set in the .env file.');
    process.exit(1);
}
const genAI = new GoogleGenerativeAI(API_KEY);
const model = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });

const generationConfig = {
    temperature: 0.4,
    topP: 1,
    topK: 32,
    maxOutputTokens: 4096,
};

const safetySettings = [
    {
        category: HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    },
    {
        category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    },
    {
        category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    },
    {
        category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    },
];

function fileToGenerativePart(buffer, mimeType) {
    return {
        inlineData: {
            data: buffer.toString('base64'),
            mimeType
        },
    };
}

app.post('/analyze', upload.single('image'), async (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: 'No image file provided.' });
    }

    const imageBuffer = req.file.buffer;
    const mimeType = req.file.mimetype;

    try {
        const parts = [
            fileToGenerativePart(imageBuffer, mimeType),
            { text: "Analyze the food in this image. Provide the estimated total calories and a breakdown of macronutrients (proteins, carbohydrates, fats) in grams. Also, give a brief description of the meal. Format the response as a JSON object with 'description', 'calories', and 'macronutrients' (an object with 'proteins', 'carbohydrates', 'fats'). If you cannot identify the food or estimate nutrition, return null for values and a relevant description." },
        ];

        const result = await model.generateContent({
            contents: [{ parts }],
            generationConfig,
            safetySettings,
        });

        const response = result.response;
        const text = response.text();

        // Attempt to parse the JSON response from Gemini
        let analysis = null;
        try {
            const cleanText = text.replace(/```json\n|```/g, '').trim();
            analysis = JSON.parse(cleanText);
        } catch (parseError) {
            console.error('Failed to parse Gemini response as JSON:', text, parseError);
            // Fallback if Gemini doesn't return perfect JSON
            analysis = {
                description: "Could not parse detailed nutrition from AI. Raw response: " + text.substring(0, 200) + "...",
                calories: null,
                macronutrients: { proteins: null, carbohydrates: null, fats: null }
            };
        }

        res.json(analysis);

    } catch (error) {
        console.error('Error analyzing image with Gemini API:', error);
        res.status(500).json({ error: 'Failed to analyze image with AI. Please ensure the image is clear and try again.' });
    }
});

app.listen(port, () => {
    console.log(`Server listening on port ${port}`);
});