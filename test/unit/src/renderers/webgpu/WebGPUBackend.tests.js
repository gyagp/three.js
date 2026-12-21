import { Fn, mrt, pass, storage, texture, uniform, vec4 } from 'three/tsl';
import {
	ArrayCamera, Color, DataTexture, DepthTexture, HalfFloatType, Mesh,
	MeshBasicMaterial, MeshBasicNodeMaterial, NodeMaterial, OrthographicCamera,
	PlaneGeometry, QuadMesh, RenderPipeline, RenderTarget, Scene,
	StorageBufferAttribute, UnsignedByteType, Vector4, WebGPURenderer
} from 'three/webgpu';
import { getSharedRenderer } from '../../nodes/tsl/gpu-test-utils.js';

export default QUnit.module( 'Renderers', () => {

	QUnit.module( 'WebGPU', () => {

		QUnit.module( 'WebGPUBackend', () => {

			QUnit.test( 'render pipelines honor the formats of all color attachments', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				// both targets share the format of the first attachment

				const targetA = new RenderTarget( 1, 1, { count: 2, type: UnsignedByteType, depthBuffer: false } );
				const targetB = new RenderTarget( 1, 1, { count: 2, type: UnsignedByteType, depthBuffer: false } );
				targetB.textures[ 1 ].type = HalfFloatType;

				const material = new NodeMaterial();
				material.fragmentNode = mrt( { output: vec4( 1 ), data: vec4( 0 ) } );

				const quad = new QuadMesh( material );
				const device = renderer.backend.device;

				device.pushErrorScope( 'validation' );

				for ( const target of [ targetA, targetB ] ) {

					target.textures[ 0 ].name = 'output';
					target.textures[ 1 ].name = 'data';

					renderer.setRenderTarget( target );
					quad.render( renderer );

				}

				const error = await device.popErrorScope();

				assert.strictEqual( error, null, 'No validation error.' );

				renderer.setRenderTarget( null );
				targetA.dispose();
				targetB.dispose();
				material.dispose();

			} );

			QUnit.test( 'command batching preserves uniform copies inside RenderPipeline', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				const previousTarget = renderer.getRenderTarget();
				const scene = new Scene();
				scene.background = new Color( 0x000000 );
				const camera = new OrthographicCamera( - 1.5, 1.5, 0.5, - 0.5, 0.01, 10 );
				camera.position.z = 1;

				const plane = new PlaneGeometry( 0.92, 0.92 );
				const materials = [];

				for ( const [ i, color ] of [ 0xff0000, 0x00ff00, 0x0000ff ].entries() ) {

					const material = new MeshBasicMaterial( { color } );
					materials.push( material );
					const mesh = new Mesh( plane, material );
					mesh.position.x = i - 1;
					mesh.renderOrder = i;
					scene.add( mesh );

				}

				const source = pass( scene, camera, { type: UnsignedByteType } );
				const pipeline = new RenderPipeline( renderer, source );
				const device = renderer.backend.device;

				device.pushErrorScope( 'validation' );

				try {

					pipeline.render();

					const width = source.renderTarget.width;
					const height = source.renderTarget.height;
					const row = await renderer.readRenderTargetPixelsAsync( source.renderTarget, 0, Math.floor( height / 2 ), width, 1 );
					const samples = [ 1 / 6, 3 / 6, 5 / 6 ].map( ( u ) => {

						const x = Math.floor( u * width );
						return [ row[ 4 * x ], row[ 4 * x + 1 ], row[ 4 * x + 2 ] ];

					} );

					assert.ok( samples[ 0 ][ 0 ] > 200 && samples[ 0 ][ 1 ] < 5 && samples[ 0 ][ 2 ] < 5, `Left plane is red: ${ samples[ 0 ] }` );
					assert.ok( samples[ 1 ][ 1 ] > 200 && samples[ 1 ][ 0 ] < 5 && samples[ 1 ][ 2 ] < 5, `Middle plane is green: ${ samples[ 1 ] }` );
					assert.ok( samples[ 2 ][ 2 ] > 200 && samples[ 2 ][ 0 ] < 5 && samples[ 2 ][ 1 ] < 5, `Right plane is blue: ${ samples[ 2 ] }` );

				} finally {

					const error = await device.popErrorScope();
					assert.strictEqual( error, null, 'No validation error.' );

					renderer.setRenderTarget( previousTarget );
					source.dispose();
					plane.dispose();
					for ( const m of materials ) m.dispose();

				}

			} );

			QUnit.test( 'command batching preserves submission order for nested render sampling earlier clear', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				const previousTarget = renderer.getRenderTarget();
				const srcRT = new RenderTarget( 16, 16 );
				const outRT = new RenderTarget( 16, 16 );
				const outerRT = new RenderTarget( 16, 16 );
				const camera = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				camera.position.z = 1;

				const geo = new PlaneGeometry( 2, 2 );
				const sampleMat = new MeshBasicNodeMaterial();
				sampleMat.colorNode = texture( srcRT.texture );
				const sampleScene = new Scene();
				sampleScene.add( new Mesh( geo, sampleMat ) );

				const outerMat = new MeshBasicMaterial( { color: 0x333333 } );
				const outerScene = new Scene();
				const triggerMesh = new Mesh( geo, outerMat );
				triggerMesh.onAfterRender = () => {

					renderer.setRenderTarget( outRT );
					renderer.render( sampleScene, camera );
					renderer.setRenderTarget( outerRT );

				};

				outerScene.add( triggerMesh );
				outerScene.add( new Mesh( geo, outerMat ) );

				try {

					renderer.setRenderTarget( srcRT );
					renderer.setClearColor( 0xff0000, 1 );
					renderer.clear();
					renderer.setRenderTarget( outerRT );
					renderer.setClearColor( 0x000000, 1 );
					renderer.render( outerScene, camera );

					const px1 = await renderer.readRenderTargetPixelsAsync( outRT, 8, 8, 1, 1 );
					assert.ok( px1[ 0 ] > 200 && px1[ 1 ] < 5, `Frame 1 nested sample sees red clear: ${ Array.from( px1 ) }` );

					renderer.setRenderTarget( srcRT );
					renderer.setClearColor( 0x00ff00, 1 );
					renderer.clear();
					renderer.setRenderTarget( outerRT );
					renderer.setClearColor( 0x000000, 1 );
					renderer.render( outerScene, camera );

					const px2 = await renderer.readRenderTargetPixelsAsync( outRT, 8, 8, 1, 1 );
					assert.ok( px2[ 1 ] > 200 && px2[ 0 ] < 5, `Frame 2 nested sample sees green clear: ${ Array.from( px2 ) }` );

				} finally {

					renderer.setRenderTarget( previousTarget );
					srcRT.dispose();
					outRT.dispose();
					outerRT.dispose();
					geo.dispose();
					sampleMat.dispose();
					outerMat.dispose();

				}

			} );

			QUnit.test( 'command batching orders staged uniform copies before nested compute dispatches', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				const previousTarget = renderer.getRenderTarget();
				const outAttr = new StorageBufferAttribute( new Float32Array( 3 ), 1 );
				const outStorage = storage( outAttr, 'float', 3 );
				const uVal = uniform( 0.0 );
				const uIdx = uniform( 0 );

				const computeNode = Fn( () => {

					outStorage.element( uIdx ).assign( uVal );

				} )().compute( 1 );

				const rt = new RenderTarget( 16, 16 );
				const camera = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				camera.position.z = 1;
				const geo = new PlaneGeometry( 1, 1 );
				const mat = new MeshBasicMaterial( { color: 0x111111 } );
				const scene = new Scene();

				const m0 = new Mesh( geo, mat );
				m0.renderOrder = 0;
				const m1 = new Mesh( geo, mat );
				m1.renderOrder = 1;
				m1.onBeforeRender = () => {

					for ( let k = 0; k < 3; k ++ ) {

						uIdx.value = k;
						uVal.value = k + 3;
						renderer.compute( computeNode );

					}

				};

				scene.add( m0, m1 );

				try {

					renderer.setRenderTarget( rt );
					renderer.setClearColor( 0x000000, 1 );
					renderer.clear();
					renderer.render( scene, camera );

					const vals = Array.from( new Float32Array( await renderer.getArrayBufferAsync( outAttr ) ) );
					assert.deepEqual( vals, [ 3, 4, 5 ], 'Nested compute observes each uniform update in order' );

				} finally {

					renderer.setRenderTarget( previousTarget );
					rt.dispose();
					geo.dispose();
					mat.dispose();

				}

			} );

			QUnit.test( 'command batching preserves dynamic uniform order across mid-pass flush and pending clearDepth', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				const previousTarget = renderer.getRenderTarget();
				const rtPrior = new RenderTarget( 16, 16 );
				const rt = new RenderTarget( 32, 16 );
				const camera = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				camera.position.z = 1;

				const geo = new PlaneGeometry( 1, 2 );
				const uColor = uniform( new Color( 1, 0, 0 ) );
				const dynTex = new DataTexture( new Uint8Array( [ 255, 255, 255, 255 ] ), 1, 1 );
				dynTex.needsUpdate = true;

				const mat0 = new MeshBasicMaterial( { color: 0x222222 } );
				const mat1 = new MeshBasicNodeMaterial();
				mat1.colorNode = vec4( uColor, 1.0 );
				const mat2 = new MeshBasicNodeMaterial();
				mat2.colorNode = vec4( uColor, 1.0 ).mul( texture( dynTex ) );

				const scene = new Scene();
				const m0 = new Mesh( geo, mat0 );
				m0.position.x = - 0.5;
				m0.renderOrder = 0;

				const m1 = new Mesh( geo, mat1 );
				m1.position.x = 0.0;
				m1.renderOrder = 1;
				m1.onBeforeRender = () => uColor.value.setRGB( 1, 0, 0 );

				const m2 = new Mesh( geo, mat2 );
				m2.position.x = 0.5;
				m2.renderOrder = 2;
				m2.onBeforeRender = () => {

					dynTex.needsUpdate = true;
					uColor.value.setRGB( 0, 1, 0 );

				};

				scene.add( m0, m1, m2 );

				const rtClear = new RenderTarget( 32, 32 );
				const clearScene = new Scene();
				clearScene.background = new Color( 0xff0000 );
				const clearMat = new MeshBasicMaterial( { color: 0x00ff00 } );
				const clearMesh = new Mesh( new PlaneGeometry( 0.5, 0.5 ), clearMat );
				clearMesh.onBeforeRender = () => renderer.clearDepth();
				clearScene.add( clearMesh );

				try {

					renderer.setRenderTarget( rt );
					renderer.render( scene, camera );
					await renderer.readRenderTargetPixelsAsync( rt, 0, 0, 1, 1 );

					renderer.setRenderTarget( rtPrior );
					renderer.clear();
					renderer.setRenderTarget( rt );
					renderer.setClearColor( 0x000000, 1 );
					renderer.render( scene, camera );

					const px = await renderer.readRenderTargetPixelsAsync( rt, 24, 8, 1, 1 );
					assert.ok( px[ 1 ] > 200 && px[ 0 ] < 5, `Newer green uniform survives mid-pass texture flush: ${ Array.from( px ) }` );

					renderer.setRenderTarget( rtClear );
					renderer.render( clearScene, camera );

					const bg = await renderer.readRenderTargetPixelsAsync( rtClear, 2, 2, 1, 1 );
					assert.ok( bg[ 0 ] > 200 && bg[ 1 ] < 5 && bg[ 3 ] === 255, `clearDepth() in onBeforeRender preserves red background: ${ Array.from( bg ) }` );

				} finally {

					renderer.setRenderTarget( previousTarget );
					rtPrior.dispose();
					rt.dispose();
					rtClear.dispose();
					dynTex.dispose();
					geo.dispose();
					clearMesh.geometry.dispose();
					mat0.dispose();
					mat1.dispose();
					mat2.dispose();
					clearMat.dispose();

				}

			} );

			QUnit.test( 'command batching handles layered ArrayCamera first-use DataTexture and external GPUDevice', async ( assert ) => {

				const renderer = await getSharedRenderer( 'webgpu' );

				if ( renderer === null || renderer.backend.isWebGPUBackend !== true ) {

					assert.ok( true, 'SKIPPED: WebGPU is not available.' );
					return;

				}

				const previousTarget = renderer.getRenderTarget();
				const depthTex = new DepthTexture( 16, 16 );
				depthTex.image.depth = 2;
				depthTex.isArrayTexture = true;
				const rt = new RenderTarget( 16, 16, { depth: 2, depthTexture: depthTex } );
				rt.texture.isArrayTexture = true;

				const c0 = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				c0.position.z = 1;
				c0.viewport = new Vector4( 0, 0, 16, 16 );
				const c1 = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				c1.position.z = 1;
				c1.viewport = new Vector4( 0, 0, 16, 16 );
				const arrCam = new ArrayCamera( [ c0, c1 ] );

				const dt = new DataTexture( new Uint8Array( [ 0, 255, 0, 255 ] ), 1, 1 );
				dt.needsUpdate = true;
				const geo = new PlaneGeometry( 2, 2 );
				const mat = new MeshBasicMaterial( { map: dt } );
				const scene = new Scene();
				scene.add( new Mesh( geo, mat ) );

				const priorRT = new RenderTarget( 8, 8 );
				const device = renderer.backend.device;
				device.pushErrorScope( 'validation' );

				try {

					renderer.setRenderTarget( priorRT );
					renderer.clear();
					renderer.setRenderTarget( rt );
					renderer.setClearColor( 0x000000, 1 );
					renderer.render( scene, arrCam );

					const px0 = await renderer.readRenderTargetPixelsAsync( rt, 8, 8, 1, 1, 0, 0 );
					const px1 = await renderer.readRenderTargetPixelsAsync( rt, 8, 8, 1, 1, 0, 1 );
					assert.ok( px0[ 1 ] > 200 && px1[ 1 ] > 200, `Layered ArrayCamera first frame rendered green: ${ Array.from( px0 ) }, ${ Array.from( px1 ) }` );

				} finally {

					const error = await device.popErrorScope();
					assert.strictEqual( error, null, 'No validation error.' );

					renderer.setRenderTarget( previousTarget );
					rt.dispose();
					priorRT.dispose();
					dt.dispose();
					geo.dispose();
					mat.dispose();

				}

				// External app-provided GPUDevice flushes immediately so external queue writes stay ordered
				const adapter = await navigator.gpu.requestAdapter();
				const extDevice = await adapter.requestDevice();
				const extRenderer = new WebGPURenderer( { antialias: false, device: extDevice } );
				extRenderer.setSize( 32, 32 );
				await extRenderer.init();

				const extTex = new DataTexture( new Uint8Array( [ 255, 0, 0, 255 ] ), 1, 1 );
				extTex.needsUpdate = true;
				const extRT = new RenderTarget( 16, 16 );
				const extCam = new OrthographicCamera( - 1, 1, 1, - 1, 0, 10 );
				extCam.position.z = 1;
				const extGeo = new PlaneGeometry( 2, 2 );
				const extMat = new MeshBasicMaterial( { map: extTex } );
				const extScene = new Scene();
				extScene.add( new Mesh( extGeo, extMat ) );

				try {

					extRenderer.setRenderTarget( extRT );
					extRenderer.render( extScene, extCam );

					const gpuTex = extRenderer.backend.get( extTex ).texture;
					extDevice.queue.writeTexture(
						{ texture: gpuTex },
						new Uint8Array( [ 0, 0, 255, 255 ] ),
						{ bytesPerRow: 4 },
						{ width: 1, height: 1 }
					);

					const px = await extRenderer.readRenderTargetPixelsAsync( extRT, 8, 8, 1, 1 );
					assert.ok( px[ 0 ] > 200 && px[ 2 ] < 5, `External GPUDevice writeTexture does not overtake prior render: ${ Array.from( px ) }` );

				} finally {

					extRT.dispose();
					extTex.dispose();
					extGeo.dispose();
					extMat.dispose();
					await extRenderer.dispose();

				}

			} );

		} );

	} );

} );
