"""
LLM client module for interacting with Gemini.
"""

import os
import logging
import json
from typing import Optional

from dotenv import load_dotenv
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

load_dotenv()

logger = logging.getLogger(__name__)


class GeminiClient:
    """Client for Gemini API interactions."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Gemini client.

        Args:
            api_key: Gemini API key (defaults to env variable)
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables"
            )

        genai.configure(api_key=self.api_key)

        self.model_name = os.getenv(
            "LLM_MODEL",
            "gemini-1.5-flash"
        )

        self.model = genai.GenerativeModel(self.model_name)

        logger.info(
            f"Initialized Gemini client with model: {self.model_name}"
        )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        json_mode: bool = False
    ) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: Prompt to send to Gemini.
            temperature: Generation temperature.
            json_mode: Request JSON-formatted output.

        Returns:
            Generated text response.
        """

        try:
            logger.info(
                f"Generating LLM response "
                f"(temperature={temperature}, json_mode={json_mode})"
            )

            generation_config = {
                "max_output_tokens": 1024,
                "temperature": temperature,
            }

            # Ask Gemini for JSON only when explicitly requested.
            if json_mode:
                generation_config["response_mime_type"] = "application/json"

            response = self.model.generate_content(
                prompt,
                generation_config=generation_config,
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT:
                        HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,

                    HarmCategory.HARM_CATEGORY_HATE_SPEECH:
                        HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,

                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT:
                        HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,

                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT:
                        HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                }
            )

            if not response.text:
                logger.warning(
                    "LLM returned empty response"
                )
                return ""

            text = response.text.strip()

            # If JSON mode was requested, validate the response
            if json_mode:
                try:
                    # Try to parse as JSON to validate
                    json.loads(text)
                    logger.info("JSON response validated successfully")
                    return text
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON response: {str(e)}")
                    # Try to extract JSON from the response if possible
                    extracted = self._extract_json(text)
                    if extracted:
                        logger.info("Extracted valid JSON from response")
                        return extracted
                    # If we can't extract valid JSON, return as-is
                    # The calling code will handle parsing errors
                    return text

            logger.info(
                "LLM response generated successfully"
            )

            return text

        except Exception as e:
            logger.error(
                f"Error generating LLM response: {str(e)}"
            )
            raise

    def _extract_json(self, text: str) -> Optional[str]:
        """
        Attempt to extract JSON from a text response.
        
        Args:
            text: Raw response text
            
        Returns:
            Extracted JSON string, or None if not found
        """
        import re
        
        # Try to find JSON object or array
        patterns = [
            r'\{[^{}]*\}',           # Simple object
            r'\[\s*\{.*\}\s*\]',     # Array of objects
            r'\{.*\}',               # Any object (greedy)
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                for match in matches:
                    try:
                        # Validate it's proper JSON
                        json.loads(match)
                        return match
                    except json.JSONDecodeError:
                        continue
        
        return None

    def generate_with_retry(
        self,
        prompt: str,
        max_retries: int = 3,
        json_mode: bool = False
    ) -> str:
        """
        Generate a response with retry logic.

        Args:
            prompt: Prompt to send.
            max_retries: Maximum number of retries.
            json_mode: Request JSON-formatted output.

        Returns:
            Generated text response.
        """

        for attempt in range(max_retries):

            try:
                response = self.generate(prompt, json_mode=json_mode)
                
                # If JSON mode is on, validate the response is valid JSON
                if json_mode:
                    try:
                        json.loads(response)
                        return response
                    except json.JSONDecodeError:
                        logger.warning(
                            f"Invalid JSON on attempt {attempt + 1}, retrying..."
                        )
                        if attempt == max_retries - 1:
                            # On last attempt, return the response anyway
                            # The caller will handle it
                            return response
                        continue
                
                return response

            except Exception as e:

                logger.warning(
                    f"LLM generation attempt "
                    f"{attempt + 1} failed: {str(e)}"
                )

                if attempt == max_retries - 1:
                    raise

        return ""