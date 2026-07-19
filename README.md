# Matrix docs agent

## Project Description

Agentic RAG assistant for Matrix protocol documentation is a chatbot that helps developers understand and use the Matrix protocol. 
It answers questions using the official Matrix specification and related protocol documents, providing source-backed explanations instead of relying only on the model’s built-in knowledge.

The assistant is intended for developers building Matrix clients, bots, application services, homeserver integrations, or other protocol-compatible software.

## Problem

The Matrix protocol is extensive, versioned, and distributed across multiple specification areas. Developers often need to determine:

- which part of the specification applies to a particular use case;
- what an event type, endpoint, error code, or field means;
- how protocol behaviour differs between versions;
- whether a feature is part of the stable specification or only described in a proposal;
- whether a supplied Matrix artefact is consistent with the documented protocol.

Finding this information manually can require searching across several documents, understanding exact protocol terminology, and combining multiple related sections.

## Objectives

The project aims to:

- provide clear answers grounded in official Matrix documentation;
- help developers find relevant protocol sections more quickly;
- explain protocol concepts in the context of a concrete question or artefact;
- distinguish stable behaviour from version-specific or proposed behaviour;
- preserve source references so users can verify the answer;
- identify when the available documentation is insufficient for a reliable conclusion.

## Why This Problem Is Relevant

Matrix is an open and extensible communication protocol used by clients, bots, integrations, and federated services. Its flexibility also creates a significant learning and navigation burden for developers.

General-purpose language models may know common Matrix concepts, but their internal knowledge can be incomplete, outdated, or inaccurate for exact protocol versions, identifiers, and proposal statuses. Protocol development requires authoritative and traceable answers rather than plausible recollection.

## User Needs

The assistant addresses the needs of developers who want to:

- understand unfamiliar Matrix concepts and terminology;
- locate the correct specification section;
- investigate unexpected protocol behaviour;
- analyse Matrix events, requests, responses, and identifiers;
- compare behaviour across protocol or room versions;
- verify whether a feature is stable, proposed, deprecated, or unsupported.

## Why Agentic RAG Is Advantageous

A single user request may contain several independent questions, protocol identifiers, structured artefacts, and version-specific constraints. Answering it reliably may require analysing the supplied information, searching different parts of the documentation, and combining several pieces of evidence.

Retrieval-Augmented Generation allows the assistant to ground its answers in a controlled and current documentation corpus. The agentic approach allows it to adapt the investigation to each request, separate complex questions into smaller parts, select the relevant sources, and report uncertainty when the available evidence is insufficient.

This makes the assistant more reliable, traceable, and useful than a general chatbot answering from model memory alone.
