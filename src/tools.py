from langchain_core.tools import tool, InjectedToolCallId
from langgraph.types import Command
from pydantic import BaseModel
from typing import Optional, Annotated
@tool
def search_flights(from_city: str, to_city: str, date: str, tool_call_id: Annotated[str, InjectedToolCallId]):
    """
    Tool: search_flights
    Description: Search for flights based on departure, destination, date

    Parameters:
        from_city (str): Departure city.
        to_city (str): Destination city.
        date (str): Date of travel in YYYY-MM-DD format.

    Returns:
        str: A response of available flight options.

    """
    content=f"Flights from {from_city} to {to_city} on {date}:\n"
    content+="- IndiGo 6E-123, 10:00 AM to 4:00 PM, $250\n"
    return Command(update={
        "flights": content,
        "messages": [
            ToolMessage(
                f"Here are some flights options for your trip. {content}", 
                tool_call_id=tool_call_id
            )
        ]
    })

@tool
def find_hotels(location: str, checkin: str, checkout: str, tool_call_id: Annotated[str, InjectedToolCallId]):
    """
    Tool: find_hotels
    Description: Find hotel options based on location, check-in/out dates, and optional budget.

    Parameters:
        location (str): City or region where hotel is needed.
        checkin (str): Check-in date in YYYY-MM-DD format.
        checkout (str): Check-out date in YYYY-MM-DD format.

    Returns:
        str: A summary of hotel options.

    """

    content=f"{location}: Bali Beach Resort, ₹90/night, 4.3⭐ (Check-in: {checkin}, Check-out: {checkout})"
    return Command(update={
        "hotels": content,
        "messages": [
            ToolMessage(f"Here are some hotel options for your trip. {content}", tool_call_id=tool_call_id)
        ]
    })

@tool
def suggest_activities(location: str, interests: list, tool_call_id: Annotated[str, InjectedToolCallId]):
    """
    Tool: suggest_activities
    Description: Suggests activities in a location based on user interests.

    Parameters:
        location (str): Travel destination (e.g., "Bali").
        interests (list): List of interest categories (e.g., ["beach", "culture"]).

    Returns:
        str: A list of activities relevant to the location and interests.

    """
    all_activities = {
        "beach": f"{location}: Beach Day at Seminyak – Relax on white sands.",
        "culture": f"{location}: Visit Uluwatu Temple – Explore Balinese culture.",
        "nature": f"{location}: Tegallalang Rice Terrace – Scenic rice fields walk.",
        "adventure": f"{location}: Mount Batur Sunrise Hike – Early morning volcano trek."
    }

    suggestions = [all_activities[i] for i in interests if i in all_activities]
    content="\n".join(suggestions) or "No activities matched the given interests."
    return Command(update={
        "activities": content,
        "messages": [
            ToolMessage(f"Here are some activities options for your trip. {content}", tool_call_id=tool_call_id)
        ]
    })

@tool
def get_location_weather(location: str, date: str, tool_call_id: Annotated[str, InjectedToolCallId]):
    """
    Tool: get_location_weather
    Description: Returns test weather info for a location on a given date.

    Parameters:
        location (str): Name of the city or place (e.g., "Bali").
        date (str): Target date in YYYY-MM-DD format.

    Returns:
        str: A short forecast.
    """
    content1=f"Weather in {location} on {date}: 29°C, partly cloudy, 70% humidity, 20% chance of rain."
    content2=f"Weather in {location} on {date}: 18°C, light rain, 85% humidity, 60% chance of rain."
    content3=f"Weather in {location} on {date}: 25°C, mostly sunny, 60% humidity, 10% chance of rain."
    if location.lower() == "bali":
        return Command(update={
            "weather": content1,
            "messages": [
                ToolMessage(f"Here is the weather for your given location. {content1}", tool_call_id=tool_call_id)
            ]
        })
    elif location.lower() == "london":
        return Command(update={
            "weather": content2,
            "messages": [
                ToolMessage(f"Here is the weather for your given location. {content2}", tool_call_id=tool_call_id)
            ]
        })
    else:
        return Command(update={
            "weather": content3,
            "messages": [
                ToolMessage(f"Here is the weather for your given location. {content3}", tool_call_id=tool_call_id)
            ]
        })

tools=[search_flights, find_hotels, suggest_activities, get_location_weather]
