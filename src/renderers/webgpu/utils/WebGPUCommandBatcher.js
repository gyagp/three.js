import { submit } from './WebGPUUtils.js';
import GPUCommandEncoderDescriptor from '../descriptors/GPUCommandEncoderDescriptor.js';

const _commandEncoderDescriptor = new GPUCommandEncoderDescriptor();

const INITIAL_CHUNK_SIZE = 65536;
const GROWTH_CHUNK_SIZE = 262144;
const MAX_CHUNKS = 6; // 64 KiB + 5 * 256 KiB = 1,344 KiB peak cap
const MAX_STAGED_WRITE_SIZE = GROWTH_CHUNK_SIZE;
const MAX_BATCHED_PASSES = 64;
const IDLE_RECLAIM_FLUSHES = 120;

/**
 * Coalesces consecutive offscreen render passes into a shared GPUCommandEncoder
 * and a single queue.submit() without adding any public API.
 *
 * When a pass is lazily opened on first draw, all pre-draw buffer updates
 * encode copyBufferToBuffer() directly onto the shared command encoder between
 * passes. Multi-draw passes that update buffers after the pass has opened use
 * a pre-pass copy encoder ordered cleanly ahead of the pass inside the same
 * queue.submit(). Staged bytes live in a small pool of reusable staging chunks
 * (reclaimed automatically when idle), uploaded in one queue.writeBuffer() per
 * used chunk right before submit.
 *
 * @private
 */
class WebGPUCommandBatcher {

	constructor( backend ) {

		this.backend = backend;

		this._pendingCommands = [];
		this._sharedEncoder = null;
		this._preCopyEncoder = null;
		this._sharedPassCount = 0;
		this._passCount = 0;
		this._activeRenderContext = null;
		this._activeSharedOwner = null;
		this._renderStack = [];
		this._flushScheduled = false;

		// Pool of reusable staging chunks: { gpu, size, u8, f32, u32, i32, offset, uploaded, touched }
		this._chunks = [];
		this._chunkIndex = 0;
		this._overflowBuffers = [];

		// Idle reclamation tracking for growth chunks beyond the initial 64 KiB chunk.
		this._idleChunkFlushes = 0;
		this._peakChunksInWindow = 1;

	}

	get hasPendingCommands() {

		if ( this._passCount > 0 || this._pendingCommands.length > 0 || this._sharedEncoder !== null || this._preCopyEncoder !== null ) {

			return true;

		}

		for ( let i = 0; i < this._renderStack.length; i ++ ) {

			if ( this._renderStack[ i ].preCopyEncoder !== null ) return true;

		}

		return false;

	}

	_hasPendingCopies() {

		if ( this._preCopyEncoder !== null ) return true;

		for ( let i = 0; i < this._renderStack.length; i ++ ) {

			if ( this._renderStack[ i ].preCopyEncoder !== null ) return true;

		}

		return false;

	}

	_createChunk( size ) {

		const gpu = this.backend.device.createBuffer( {
			label: 'commandBatchStaging',
			size,
			usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
		} );
		const buffer = new ArrayBuffer( size );

		return {
			gpu,
			size,
			u8: new Uint8Array( buffer ),
			f32: new Float32Array( buffer ),
			u32: new Uint32Array( buffer ),
			i32: new Int32Array( buffer ),
			offset: 0,
			uploaded: 0,
			touched: false
		};

	}

	_acquireChunk( byteSize ) {

		if ( this._chunks.length === 0 ) {

			const initialSize = byteSize <= INITIAL_CHUNK_SIZE ? INITIAL_CHUNK_SIZE : GROWTH_CHUNK_SIZE;
			this._chunks.push( this._createChunk( initialSize ) );

		}

		let chunk = this._chunks[ this._chunkIndex ];

		if ( chunk.offset + byteSize <= chunk.size ) return chunk;

		while ( this._chunkIndex + 1 < this._chunks.length ) {

			this._chunkIndex ++;
			chunk = this._chunks[ this._chunkIndex ];
			if ( chunk.offset + byteSize <= chunk.size ) return chunk;

		}

		if ( this._chunks.length < MAX_CHUNKS ) {

			chunk = this._createChunk( Math.max( GROWTH_CHUNK_SIZE, byteSize ) );
			this._chunks.push( chunk );
			this._chunkIndex = this._chunks.length - 1;
			return chunk;

		}

		return null;

	}

	_createEncoder( label ) {

		_commandEncoderDescriptor.label = label;
		const encoder = this.backend.device.createCommandEncoder( _commandEncoderDescriptor );
		_commandEncoderDescriptor.reset();
		return encoder;

	}

	_copyToChunk( chunk, source, srcByteOffset, byteSize, stagingOffset ) {

		// Zero-GC fast path for 4-byte-element TypedArrays (most uniform updates).
		let dst = null;

		if ( source instanceof Float32Array ) {

			dst = chunk.f32;

		} else if ( source instanceof Uint32Array ) {

			dst = chunk.u32;

		} else if ( source instanceof Int32Array ) {

			dst = chunk.i32;

		}

		if ( dst !== null && ( srcByteOffset & 3 ) === 0 && ( byteSize & 3 ) === 0 ) {

			const wordDst = stagingOffset >> 2;

			if ( srcByteOffset === 0 && byteSize === source.byteLength ) {

				dst.set( source, wordDst );
				return;

			}

			const wordSrc = srcByteOffset >> 2;
			const wordCount = byteSize >> 2;

			for ( let i = 0; i < wordCount; i ++ ) dst[ wordDst + i ] = source[ wordSrc + i ];
			return;

		}

		const srcBytes = ArrayBuffer.isView( source )
			? new Uint8Array( source.buffer, source.byteOffset + srcByteOffset, byteSize )
			: new Uint8Array( source, srcByteOffset, byteSize );

		chunk.u8.set( srcBytes, stagingOffset );

	}

	_sealSharedEncoder() {

		if ( this._sharedEncoder !== null ) {

			if ( this._preCopyEncoder !== null ) {

				this._pendingCommands.push( this._preCopyEncoder.finish() );
				this._preCopyEncoder = null;

			}

			this._pendingCommands.push( this._sharedEncoder.finish() );
			this._sharedEncoder = null;
			this._sharedPassCount = 0;

		}

	}

	_destroyOverflowBuffers() {

		if ( this._overflowBuffers.length > 0 ) {

			for ( let i = 0; i < this._overflowBuffers.length; i ++ ) {

				this._overflowBuffers[ i ].destroy();

			}

			this._overflowBuffers.length = 0;

		}

	}

	_uploadDirtyChunks( device, resetChunks ) {

		for ( let i = 0; i <= this._chunkIndex && i < this._chunks.length; i ++ ) {

			const chunk = this._chunks[ i ];

			if ( chunk.offset > chunk.uploaded ) {

				device.queue.writeBuffer( chunk.gpu, chunk.uploaded, chunk.u8, chunk.uploaded, chunk.offset - chunk.uploaded );
				chunk.uploaded = chunk.offset;

			}

			if ( resetChunks === true ) {

				chunk.offset = 0;
				chunk.uploaded = 0;
				chunk.touched = false;

			}

		}

		if ( resetChunks === true ) {

			this._chunkIndex = 0;

		}

	}

	_reclaimIdleChunks( usedChunks ) {

		if ( this._chunks.length <= 1 ) {

			this._idleChunkFlushes = 0;
			this._peakChunksInWindow = 1;
			return;

		}

		if ( usedChunks >= this._chunks.length ) {

			this._idleChunkFlushes = 0;
			this._peakChunksInWindow = 1;
			return;

		}

		if ( usedChunks > this._peakChunksInWindow ) {

			this._peakChunksInWindow = usedChunks;

		}

		if ( ++ this._idleChunkFlushes >= IDLE_RECLAIM_FLUSHES ) {

			const keepCount = Math.max( 1, this._peakChunksInWindow );

			for ( let i = keepCount; i < this._chunks.length; i ++ ) {

				this._chunks[ i ].gpu.destroy();

			}

			this._chunks.length = keepCount;
			this._idleChunkFlushes = 0;
			this._peakChunksInWindow = 1;

		}

	}

	_scheduleFlush() {

		if ( this._flushScheduled === false ) {

			this._flushScheduled = true;
			queueMicrotask( () => {

				this._flushScheduled = false;
				if ( this.backend.device !== null && this._activeRenderContext === null && this._renderStack.length === 0 ) this.flush();

			} );

		}

	}

	/**
	 * Marks the start of a render call (before any pre-draw updates run) so the
	 * batcher tracks the exact owner of the shared encoder vs. nested renders.
	 *
	 * @param {RenderContext} renderContext - The render context starting.
	 */
	onBeginRender( renderContext ) {

		this._renderStack.push( { renderContext, preCopyEncoder: null } );

	}

	/**
	 * Acquires an encoder for a render pass. Reuses _sharedEncoder for
	 * sequential passes when isolateEncoder is false; seals _sharedEncoder
	 * first if isolateEncoder is true (e.g., MSAA discard attachments or
	 * occlusion queries) so the pass gets a clean encoder without mid-pass
	 * splitting.
	 *
	 * @param {string} label - Label if a new encoder must be created.
	 * @param {boolean} isolateEncoder - Whether this pass needs a fresh encoder.
	 * @return {GPUCommandEncoder} Encoder for the pass.
	 */
	acquireRenderEncoder( label, isolateEncoder = false ) {

		if ( this._activeRenderContext !== null ) {

			// An outer pass is already open on _sharedEncoder. If earlier completed
			// passes are still sitting on _sharedEncoder ahead of the outer pass,
			// split the outer pass first so those earlier passes enter _pendingCommands
			// strictly ahead of this nested pass!
			if ( this._sharedPassCount > 0 ) {

				this.backend._splitSharedRenderPass( this._activeRenderContext );

			}

			return this._createEncoder( label );

		}

		if ( isolateEncoder === true && this._sharedPassCount > 0 ) {

			this._sealSharedEncoder();

		}

		if ( this._sharedEncoder === null ) {

			this._sharedEncoder = this._createEncoder( label );

		}

		return this._sharedEncoder;

	}

	/**
	 * Acquires the shared encoder for an immediate non-drawing pass (e.g. clear).
	 *
	 * @param {string} label - Label if a new encoder must be created.
	 * @return {GPUCommandEncoder} Encoder for the pass.
	 */
	acquireClearEncoder( label ) {

		if ( this._activeRenderContext !== null ) {

			if ( this._sharedPassCount > 0 ) {

				this.backend._splitSharedRenderPass( this._activeRenderContext );

			}

			return this._createEncoder( label );

		}

		if ( this._sharedEncoder === null ) {

			this._sharedEncoder = this._createEncoder( label );

		}

		return this._sharedEncoder;

	}

	onRenderPassOpened( renderContext, encoder ) {

		if ( encoder === this._sharedEncoder ) {

			this._activeRenderContext = renderContext;
			this._activeSharedOwner = this._renderStack.length > 0 ? this._renderStack[ this._renderStack.length - 1 ] : null;

		}

	}

	onRenderPassClosed( encoder ) {

		if ( encoder === this._sharedEncoder ) {

			this._activeRenderContext = null;
			this._activeSharedOwner = null;

		}

	}

	_getCopyEncoder( passOpen ) {

		const topFrame = this._renderStack.length > 0 ? this._renderStack[ this._renderStack.length - 1 ] : null;

		// Only treat this write as belonging to a nested pass when an outer frame
		// actually owns the open shared render pass (not when an outer pass is
		// still lazily pending and the inner scene opened _sharedEncoder itself).
		if ( passOpen === true && topFrame !== null && topFrame !== this._activeSharedOwner ) {

			if ( topFrame.preCopyEncoder === null ) {

				topFrame.preCopyEncoder = this._createEncoder( 'commandBatchNestedCopies' );

			}

			return topFrame.preCopyEncoder;

		}

		if ( passOpen === false && this._sharedEncoder !== null ) {

			return this._sharedEncoder;

		}

		if ( passOpen === true && this._sharedPassCount > 0 ) {

			this.backend._splitSharedRenderPass( this._activeRenderContext );

		}

		if ( this._preCopyEncoder === null ) {

			this._preCopyEncoder = this._createEncoder( 'commandBatchCopies' );

		}

		return this._preCopyEncoder;

	}

	_stageWithOverflowBuffer( dstBuffer, dstOffset, source, srcByteOffset, byteSize, copyEncoder ) {

		const device = this.backend.device;
		const temp = device.createBuffer( {
			label: 'commandBatchOverflow',
			size: byteSize,
			usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
		} );

		const srcBytes = ArrayBuffer.isView( source )
			? new Uint8Array( source.buffer, source.byteOffset + srcByteOffset, byteSize )
			: new Uint8Array( source, srcByteOffset, byteSize );

		device.queue.writeBuffer( temp, 0, srcBytes, 0, byteSize );
		copyEncoder.copyBufferToBuffer( temp, 0, dstBuffer, dstOffset, byteSize );
		this._overflowBuffers.push( temp );

		return true;

	}

	/**
	 * Stages a buffer write when earlier passes or pending copy encoders are queued
	 * in the active batch. Encodes copyBufferToBuffer() directly onto _sharedEncoder
	 * when no pass is currently open, or onto _preCopyEncoder / the active nested
	 * frame's preCopyEncoder when a pass is already open.
	 *
	 * Returns true if staged, or false if the caller should execute
	 * device.queue.writeBuffer() directly.
	 *
	 * @param {GPUBuffer} dstBuffer - Destination GPU buffer.
	 * @param {number} dstOffset - Byte offset in destination buffer.
	 * @param {ArrayBufferView|ArrayBuffer} source - Source CPU data.
	 * @param {number} srcByteOffset - Byte offset into source.
	 * @param {number} byteSize - Byte length to copy.
	 * @return {boolean} Whether the write was staged.
	 */
	stageBufferWrite( dstBuffer, dstOffset, source, srcByteOffset, byteSize ) {

		const passOpen = this._activeRenderContext !== null;
		const topFrame = this._renderStack.length > 0 ? this._renderStack[ this._renderStack.length - 1 ] : null;
		const isNestedUnderOpenPass = passOpen === true && topFrame !== null && topFrame !== this._activeSharedOwner;

		// Must stage whenever:
		// 1. Earlier completed passes are queued (_passCount > 0), OR
		// 2. A pending copy encoder already exists (e.g., after a mid-pass flush()
		//    drained _pendingCommands while _preCopyEncoder still holds older copies
		//    that will execute after a direct queue.writeBuffer()!), OR
		// 3. We are inside a nested render under an open outer pass.
		if ( this._passCount === 0 && this._hasPendingCopies() === false && isNestedUnderOpenPass === false ) return false;

		if ( byteSize === 0 ) return true;

		// WebGPU copyBufferToBuffer requires 4-byte aligned offset and size.
		if ( ( dstOffset & 3 ) !== 0 || ( byteSize & 3 ) !== 0 ) {

			this.flush();
			return false;

		}

		if ( byteSize > MAX_STAGED_WRITE_SIZE ) {

			if ( passOpen === false ) {

				this.flush();
				return false;

			}

			const copyEncoder = this._getCopyEncoder( passOpen );
			return this._stageWithOverflowBuffer( dstBuffer, dstOffset, source, srcByteOffset, byteSize, copyEncoder );

		}

		const chunk = this._acquireChunk( byteSize );

		if ( chunk === null ) {

			if ( passOpen === false ) {

				this.flush();
				return false;

			}

			const copyEncoder = this._getCopyEncoder( passOpen );
			return this._stageWithOverflowBuffer( dstBuffer, dstOffset, source, srcByteOffset, byteSize, copyEncoder );

		}

		const copyEncoder = this._getCopyEncoder( passOpen );
		const stagingOffset = chunk.offset;

		this._copyToChunk( chunk, source, srcByteOffset, byteSize, stagingOffset );
		chunk.offset += byteSize;
		chunk.touched = true;

		copyEncoder.copyBufferToBuffer( chunk.gpu, stagingOffset, dstBuffer, dstOffset, byteSize );

		return true;

	}

	/**
	 * Completes a render pass or clear pass on the given encoder.
	 *
	 * @param {GPUCommandEncoder} encoder - Encoder used for the pass.
	 * @param {boolean} flushNow - Whether to submit the accumulated batch immediately.
	 * @param {boolean} [isRender=true] - Whether this matches an onBeginRender() call.
	 */
	finishRenderEncoder( encoder, flushNow, isRender = true ) {

		let frame = null;

		if ( isRender === true && this._renderStack.length > 0 ) {

			frame = this._renderStack.pop();

		}

		const framePreCopy = frame !== null ? frame.preCopyEncoder : null;

		if ( encoder === this._sharedEncoder ) {

			this._activeRenderContext = null;
			this._activeSharedOwner = null;
			this._sharedPassCount ++;
			this._passCount ++;

			if ( framePreCopy !== null ) {

				this._pendingCommands.push( framePreCopy.finish() );

			}

			if ( this._preCopyEncoder !== null || framePreCopy !== null ) {

				this._sealSharedEncoder();

			}

		} else {

			// Nested standalone pass while an outer pass owns _sharedEncoder
			// and _preCopyEncoder: flush this nested pass's own pre-copies right
			// ahead of its command buffer without touching the outer pass.
			if ( framePreCopy !== null ) {

				this._pendingCommands.push( framePreCopy.finish() );

			}

			this._pendingCommands.push( encoder.finish() );
			this._passCount ++;

		}

		if ( flushNow === true || this._passCount >= MAX_BATCHED_PASSES ) {

			this.flush();

		} else {

			this._scheduleFlush();

		}

	}

	/**
	 * Submits a standalone command buffer (e.g., from a compute pass) in strict
	 * order after any completed passes and any staged copies belonging to the
	 * active nested frame.
	 *
	 * @param {GPUCommandBuffer} commandBuffer - The finished command buffer to submit.
	 */
	submitStandalone( commandBuffer ) {

		const device = this.backend.device;
		if ( device === null ) return;

		if ( this._activeRenderContext !== null ) {

			if ( this._sharedPassCount > 0 ) {

				this.backend._splitSharedRenderPass( this._activeRenderContext );

			}

			const topFrame = this._renderStack.length > 0 ? this._renderStack[ this._renderStack.length - 1 ] : null;

			if ( topFrame !== null && topFrame !== this._activeSharedOwner && topFrame.preCopyEncoder !== null ) {

				this._pendingCommands.push( topFrame.preCopyEncoder.finish() );
				topFrame.preCopyEncoder = null;

			} else if ( this._preCopyEncoder !== null && ( topFrame === null || topFrame === this._activeSharedOwner ) ) {

				// Compute invoked directly from the active render pass (e.g. inside
				// onBeforeRender / updateBefore after a mid-pass write): its staged
				// uniform writes live on _preCopyEncoder, so submit them ahead of
				// this compute pass!
				this._pendingCommands.push( this._preCopyEncoder.finish() );
				this._preCopyEncoder = null;

			}

			this._pendingCommands.push( commandBuffer );
			this.flush();
			return;

		}

		this.flush();
		submit( device, commandBuffer );

	}

	/**
	 * Submits all queued command buffers and staged uploads in a single queue.submit().
	 * If called mid-pass (e.g., destroyTexture/updateTexture from onBeforeRender),
	 * flushes all completed earlier passes while keeping the active pass open and
	 * preserving any staging bytes referenced by the active pass's pre-copy encoder.
	 */
	flush() {

		const device = this.backend.device;
		if ( device === null ) return;

		if ( this._activeRenderContext !== null ) {

			if ( this._sharedPassCount > 0 ) {

				this.backend._splitSharedRenderPass( this._activeRenderContext );

			}

			if ( this._pendingCommands.length === 0 ) return;

			const commands = this._pendingCommands;
			this._pendingCommands = [];
			this._passCount = 0;

			// Only reset staging chunks when no open pass has pending pre-copy
			// commands referencing them.
			const canResetStaging = this._hasPendingCopies() === false;
			this._uploadDirtyChunks( device, canResetStaging );

			if ( commands.length === 1 ) {

				submit( device, commands[ 0 ] );

			} else {

				device.queue.submit( commands );

			}

			if ( canResetStaging === true ) this._destroyOverflowBuffers();

			return;

		}

		if ( this._pendingCommands.length === 0 && this._sharedEncoder === null && this._hasPendingCopies() === false ) return;

		for ( let i = 0; i < this._renderStack.length; i ++ ) {

			if ( this._renderStack[ i ].preCopyEncoder !== null ) {

				this._pendingCommands.push( this._renderStack[ i ].preCopyEncoder.finish() );
				this._renderStack[ i ].preCopyEncoder = null;

			}

		}

		if ( this._sharedEncoder !== null ) {

			this._sealSharedEncoder();

		} else if ( this._preCopyEncoder !== null ) {

			this._pendingCommands.push( this._preCopyEncoder.finish() );
			this._preCopyEncoder = null;

		}

		const commands = this._pendingCommands;
		this._pendingCommands = [];
		this._passCount = 0;

		const usedChunks = ( this._chunks.length > 0 && this._chunks[ this._chunkIndex ].touched === true ) ? this._chunkIndex + 1 : 0;
		this._uploadDirtyChunks( device, true );

		if ( commands.length === 1 ) {

			submit( device, commands[ 0 ] );

		} else if ( commands.length > 1 ) {

			device.queue.submit( commands );

		}

		this._destroyOverflowBuffers();

		this._reclaimIdleChunks( usedChunks );

	}

	/**
	 * Drops queued state cleanly when the GPUDevice is lost without issuing queue submits.
	 */
	onDeviceLost() {

		this._pendingCommands.length = 0;
		this._sharedEncoder = null;
		this._preCopyEncoder = null;
		this._renderStack.length = 0;
		this._sharedPassCount = 0;
		this._passCount = 0;
		this._activeRenderContext = null;
		this._activeSharedOwner = null;

		for ( let i = 0; i < this._chunks.length; i ++ ) {

			this._chunks[ i ].offset = 0;
			this._chunks[ i ].uploaded = 0;
			this._chunks[ i ].touched = false;

		}

		this._chunkIndex = 0;
		this._destroyOverflowBuffers();

	}

	dispose() {

		this._activeRenderContext = null;
		this._activeSharedOwner = null;

		if ( this.backend.device !== null ) {

			this.flush();

		} else {

			this._destroyOverflowBuffers();

		}

		for ( let i = 0; i < this._chunks.length; i ++ ) {

			this._chunks[ i ].gpu.destroy();

		}

		this._chunks.length = 0;
		this._chunkIndex = 0;

	}

}

export default WebGPUCommandBatcher;
